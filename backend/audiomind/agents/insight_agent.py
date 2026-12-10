"""Agent 3 – Information & Insight Extraction, summaries and free-form custom analysis (tool-using ReAct loop)."""
from __future__ import annotations

import json

from .. import config, db
from ..tools.registry import ToolError
from ..utils import content_words, dedupe_by, fmt_ts, lang_name, quote_supported, stable_hash
from .base import Agent, Ctx, TaskError
from .common import GROUND, corrections_hint, feedback_hint, lang_rule, make_windows, seg_lines, summary_vkey

INSIGHT_SYS = """You are the Information Extraction agent of AudioMind. From the transcript window extract ONLY what is actually said.
Categories (leave a list empty if nothing fits – never pad):
- concepts: {{term, definition (as explained by the speaker), seg}}
- arguments: {{claim, support (evidence/reasoning given), stance: "for"|"against"|"neutral", speaker (label or null), seg}}  – include differing viewpoints and agreements/disagreements
- examples: {{example, illustrates (the concept it explains), kind: "example"|"case_study"|"analogy", seg}}
- qa: {{question, answer (null if the recording never answers it), seg (where asked), answer_seg (or null)}}
- references: {{text, type: "person"|"organization"|"book"|"paper"|"date"|"statistic"|"figure"|"other", context, seg}}
- actions: {{text, type: "task"|"recommendation"|"decision"|"next_step", owner (or null), seg}}
- conclusions: {{text, seg}}
- keywords: [important terms/phrases]
- uncertainties: [anything unclear, contradictory or ambiguous in this window]
Every item MUST include "seg" (segment id from [id|time]) and "quote": a SHORT verbatim excerpt (≤ 15 words) from that segment copied exactly from the transcript so it can be verified.
{ground}
{lang}
Return JSON with exactly these keys: concepts, arguments, examples, qa, references, actions, conclusions, keywords, uncertainties."""


class InsightAgent(Agent):
    id = "insight"
    name = "Insight & Summary Agent"
    role = "Extracts concepts, arguments, examples, Q&A, references, action items; writes summaries; runs custom analyses."
    handlers = {"insights": "insights", "summary": "summary", "custom_analysis": "custom"}

    # ------------------------------------------------------------------ insights
    def insights(self, ctx: Ctx) -> dict:
        segs = ctx.segments()
        if not segs:
            raise TaskError("There is no transcript to analyse yet.")
        lang = ctx.analysis_lang()
        topics = db.get_artifact(ctx.rec_id, "topics", None)
        if topics:
            ctx.handoff("Topic Structure Agent", "Insight Agent", f"{len(topics['data']['topics'])} topic boundaries reused to place insights")
        windows = make_windows(segs, config.settings.window_chars)
        sys_p = INSIGHT_SYS.format(ground=GROUND, lang=lang_rule(lang)) + "\n" + " ".join(x for x in (corrections_hint(ctx.rec_id), ctx.params.get("feedback") and "QA feedback to address: " + ctx.params["feedback"]) if x)
        agg: dict[str, list] = {k: [] for k in ("concepts", "arguments", "examples", "qa", "references", "actions", "conclusions", "keywords", "uncertainties")}
        for wi, w in enumerate(windows):
            ctx.progress(0.05 + 0.8 * wi / len(windows))
            res = ctx.llm.json("insights_map", sys_p, f"TRANSCRIPT WINDOW {wi + 1}/{len(windows)}:\n{seg_lines(w)}", payload={"segments": w, "lang": lang}, max_tokens=4096)
            if not isinstance(res, dict):
                raise TaskError("The model returned an unusable extraction.", retriable=True)
            for k in agg:
                v = res.get(k) or []
                agg[k] += v if isinstance(v, list) else []
            ctx.log("info", f"window {wi + 1}/{len(windows)} extracted")
        out, stats = self._clean(agg, segs, topics["data"] if topics else None)
        out["language"] = lang
        if stats["unverified"]:
            ctx.warn(f"{stats['unverified']} of {stats['total']} extracted items could not be matched to a verbatim quote and are flagged as unverified.")
        ctx.tools.call("db_save_artifact", recording_id=ctx.rec_id, kind="insights", data=out, lang=lang, variant="", meta=stats)
        n = {k: len(v) for k, v in out.items() if isinstance(v, list)}
        return {"summary": f"{n.get('concepts', 0)} concepts · {n.get('arguments', 0)} arguments · {n.get('examples', 0)} examples · {n.get('qa', 0)} Q&A · {n.get('actions', 0)} actions · {n.get('references', 0)} references",
                "artifact": "insights", "counts": n, "verification": stats}

    def _clean(self, agg: dict, segs: list[dict], topics: dict | None) -> tuple[dict, dict]:
        by_idx = {s["idx"]: s for s in segs}
        full = " ".join(s["text"] for s in segs)
        stats = {"total": 0, "unverified": 0}

        def locate(item: dict) -> dict | None:
            try:
                seg = int(item.get("seg"))
            except Exception:
                seg = None
            quote = str(item.get("quote") or "").strip()
            ok = False
            if seg in by_idx:
                hay = " ".join(by_idx[j]["text"] for j in range(max(0, seg - 1), min(len(segs), seg + 2)) if j in by_idx)
                ok = bool(quote) and quote_supported(quote, hay)
            if not ok and quote:  # try to relocate the quote anywhere nearby (the model may have mis-numbered the segment)
                for s in segs:
                    if quote_supported(quote, s["text"], 0.85):
                        seg, ok = s["idx"], True
                        break
            if seg not in by_idx:
                return None
            item["seg"], item["start"], item["verified"] = seg, by_idx[seg]["start"], ok
            if topics:
                tp = next((t for t in topics["topics"] for o in t["occurrences"] if o["seg_start"] <= seg <= o["seg_end"]), None)
                item["topic"] = tp["title"] if tp else None
            stats["total"] += 1
            stats["unverified"] += 0 if ok else 1
            return item

        out: dict = {}
        for k, key in (("concepts", "term"), ("arguments", "claim"), ("examples", "example"), ("references", "text"), ("actions", "text"), ("conclusions", "text")):
            items = [it for it in (locate(x) for x in agg[k] if isinstance(x, dict) and x.get(key)) if it]
            out[k] = sorted(dedupe_by(items, lambda i, key=key: i.get(key)), key=lambda i: i["seg"])
        qa = []
        for x in agg["qa"]:
            if not isinstance(x, dict) or not x.get("question"):
                continue
            it = locate(x)
            if not it:
                continue
            ans = (it.get("answer") or None)
            it["answer"] = ans if ans and str(ans).strip().lower() not in ("null", "none", "") else None
            it["status"] = "answered" if it["answer"] else "unanswered"
            it["asked_at"] = it["start"]
            try:
                aseg = int(it.get("answer_seg"))
                it["answered_at"] = by_idx[aseg]["start"] if aseg in by_idx else None
            except Exception:
                it["answered_at"] = None
            qa.append(it)
        out["qa"] = sorted(dedupe_by(qa, lambda i: i["question"]), key=lambda i: i["seg"])
        # keywords: model-proposed terms re-scored by their actual frequency in the transcript (programmatic ground truth)
        words = content_words(full)
        text_l = full.lower()
        kw = []
        for k in dict.fromkeys(str(x).strip() for x in agg["keywords"] if str(x).strip()):
            c = text_l.count(k.lower())
            if c:
                kw.append({"term": k, "count": c})
        if len(kw) < 8:
            from collections import Counter
            for w, c in Counter(words).most_common(20):
                if c >= 3 and not any(w in x["term"].lower() for x in kw):
                    kw.append({"term": w, "count": c})
        out["keywords"] = sorted(kw, key=lambda x: -x["count"])[:30]
        out["uncertainties"] = list(dict.fromkeys(str(x) for x in agg["uncertainties"] if x))[:12]
        return out, stats

    # ------------------------------------------------------------------ summaries
    def summary(self, ctx: Ctx) -> dict:
        segs = ctx.segments()
        if not segs:
            raise TaskError("There is no transcript to summarise yet.")
        p = ctx.params
        variant, level, focus, lang = p.get("variant", "quick"), p.get("level", "standard"), (p.get("focus") or "").strip(), ctx.analysis_lang()
        topics = db.get_artifact(ctx.rec_id, "topics", None)
        source_text, notes_used = self._source_text(ctx, segs, focus)
        guide = {"brief": "Be very concise.", "standard": "Use a balanced level of detail.", "deep": "Be thorough and detailed; include supporting explanations, examples and nuance."}.get(level, "")
        extra = " ".join(x for x in (f"FOCUS: concentrate on {focus}." if focus else "", corrections_hint(ctx.rec_id), p.get("feedback") and "QA feedback: " + p["feedback"]) if x)
        base = f"You are the Summary step of AudioMind. {GROUND} {guide} {lang_rule(lang)} {extra}\n"
        payload = {"segments": segs, "lang": lang, "src_lang": ctx.rec.get("language"), "level": level, "focus": focus, "topics": topics["data"] if topics else None, "variant": variant}
        if variant == "quick":
            sys_p = base + 'Write a QUICK summary. Return JSON {"headline":str,"overview":str (3-5 sentences),"subject":str,"purpose":str,"key_points":[{"text":str,"seg":int}] (3-6 points)}'
            res = ctx.llm.json("summary_quick", sys_p, source_text, payload=payload, max_tokens=1500)
            data = self._refs(res, segs, ("key_points",))
        elif variant == "detailed":
            if topics:
                ctx.handoff("Topic Structure Agent", "Insight Agent", "topic outline used to organise the detailed summary")
            outline = ("TOPIC OUTLINE:\n" + "\n".join(f"- {t['title']} ({fmt_ts(t['start'])}): {t['summary']}" for t in topics["data"]["topics"]) + "\n\n") if topics else ""
            sys_p = base + 'Write a DETAILED summary organised in sections that follow the order of the recording. Return JSON {"overview":str,"sections":[{"heading":str,"body":str (one or more paragraphs),"seg":int}],"conclusions":[str]}'
            res = ctx.llm.json("summary_detailed", sys_p, outline + source_text, payload=payload, max_tokens=4096)
            data = self._refs(res, segs, ("sections",))
        elif variant == "takeaways":
            sys_p = base + 'Extract the KEY TAKEAWAYS a listener should remember (important conclusions, recommendations, lessons; 4-8 items). Return JSON {"takeaways":[{"text":str,"why":str (why it matters, one sentence),"seg":int}]}'
            res = ctx.llm.json("summary_takeaways", sys_p, source_text, payload=payload, max_tokens=1500)
            data = self._refs(res, segs, ("takeaways",))
        elif variant == "sections":
            if not topics:
                raise TaskError("Section summaries need the topic breakdown first.")
            ctx.handoff("Topic Structure Agent", "Insight Agent", f"{len(topics['data']['topics'])} topics → one summary per section")
            sections = []
            tlist = topics["data"]["topics"]
            for i, t in enumerate(tlist):
                ctx.progress(0.1 + 0.8 * i / max(1, len(tlist)))
                parts = [segs[o["seg_start"]:o["seg_end"] + 1] for o in t["occurrences"]]
                txt = "\n".join(seg_lines(pp) for pp in parts)[:7000]
                sys_p = base + f'Summarise this section of the recording titled "{t["title"]}" ({"3-4 sentences" if level != "deep" else "a thorough paragraph"}). Return JSON {{"summary":str}}'
                r = ctx.llm.json("summary_section", sys_p, txt, payload={**payload, "topic": t}, max_tokens=900)
                sections.append({"topic_id": t["id"], "title": t["title"], "start": t["start"], "end": t["end"], "seg": t["seg_start"], "summary": (r.get("summary") if isinstance(r, dict) else str(r)) or t["summary"]})
            data = {"sections": sections}
        else:
            raise TaskError(f"Unknown summary variant '{variant}'.")
        vkey = summary_vkey(variant, level, focus)
        meta = {"level": level, "focus": focus, "source": "notes" if notes_used else "transcript"}
        ctx.tools.call("db_save_artifact", recording_id=ctx.rec_id, kind="summary", data={**data, "language": lang}, lang=lang, variant=vkey, meta=meta)
        return {"summary": f"{variant} summary ({level}{', focus: ' + focus if focus else ''}) in {lang_name(lang)}", "artifact": "summary", "variant": vkey}

    def _refs(self, res: dict, segs: list[dict], lists: tuple[str, ...]) -> dict:
        if not isinstance(res, dict):
            raise TaskError("The model returned an unusable summary.", retriable=True)
        n = len(segs)
        for k in lists:
            for it in res.get(k) or []:
                try:
                    s = max(0, min(n - 1, int(it.get("seg"))))
                except Exception:
                    s = None
                if s is not None:
                    it["seg"], it["start"] = s, segs[s]["start"]
        return res

    def _source_text(self, ctx: Ctx, segs: list[dict], focus: str) -> tuple[str, bool]:
        total = sum(len(s["text"]) for s in segs)
        if total <= config.settings.window_chars * 1.3:
            return "TRANSCRIPT:\n" + seg_lines(segs), False
        # long recording: reuse (or create once) compact section notes – an intermediate artifact shared by all summary variants
        key = stable_hash([len(segs), total])
        cached = db.get_artifact(ctx.rec_id, "notes", "", key)
        if cached:
            ctx.log("reuse", "Reusing cached section notes from an earlier summary (no need to re-read the whole transcript)")
            notes = cached["data"]["notes"]
        else:
            notes = []
            wins = make_windows(segs, config.settings.window_chars)
            for i, w in enumerate(wins):
                ctx.progress(0.05 + 0.5 * i / len(wins))
                r = ctx.llm.json("summary_notes", f"Condense this transcript window into 6-12 factual bullet notes (who/what/numbers/decisions), in {lang_name(ctx.analysis_lang())}. {GROUND} Return JSON {{\"notes\":[{{\"text\":str,\"seg\":int}}]}}",
                                 seg_lines(w), payload={"segments": w}, max_tokens=1500)
                notes += [n for n in (r.get("notes") if isinstance(r, dict) else []) if isinstance(n, dict) and n.get("text")]
            db.save_artifact(ctx.rec_id, "notes", {"notes": notes}, "", key, {})
        by = {s["idx"]: s for s in segs}
        lines = []
        for n in notes:
            try:
                s = by[int(n["seg"])]
                lines.append(f"[{s['idx']}|{fmt_ts(s['start'])}] {n['text']}")
            except Exception:
                lines.append(f"- {n['text']}")
        return "SECTION NOTES (condensed from the full transcript, in order):\n" + "\n".join(lines), True

    # ------------------------------------------------------------------ custom analysis (agentic tool use)
    def custom(self, ctx: Ctx) -> dict:
        from .react import react
        instr = (ctx.params.get("instruction") or "").strip()
        if not instr:
            raise TaskError("No analysis instruction was given.")
        segs = ctx.segments()
        by = {s["idx"]: s for s in segs}
        lang = ctx.analysis_lang()
        topics = db.get_artifact(ctx.rec_id, "topics", None)
        tr = ctx.params.get("time_range")
        if tr:
            segs_scope = [s for s in segs if tr[0] <= s["start"] <= tr[1]]
        else:
            segs_scope = segs
        tool_impl = {
            "search_transcript": lambda a: self._t_search(ctx, a),
            "get_range": lambda a: self._t_range(segs_scope, a),
            "get_topics": lambda a: [{"id": t["id"], "title": t["title"], "start": t["start"], "end": t["end"], "seg_start": t["seg_start"], "seg_end": t["seg_end"]} for t in (topics["data"]["topics"] if topics else [])],
            "find_numbers": lambda a: ctx.tools.call("find_numbers", segments=segs_scope)[:60],
            "calculator": lambda a: ctx.tools.call("calculator", expression=str(a.get("expression", ""))),
        }
        tool_doc = ("search_transcript {query:str,k:int} → top passages with seg ids and times\n"
                    "get_range {start_seg:int,end_seg:int} → transcript lines\nget_topics {} → topic outline with seg ranges\n"
                    "find_numbers {} → every number/percentage/figure with its segment (statistics extraction)\ncalculator {expression:str} → arithmetic")
        goal = (f"USER INSTRUCTION: {instr}\n"
                + (f"Restrict the analysis to {fmt_ts(tr[0])}–{fmt_ts(tr[1])}.\n" if tr else "")
                + "Plan which tools to call, gather evidence, then produce the analysis. Cite segment ids for every claim.")
        final_schema = ('{"title":str,"blocks":[{"heading":str,"body":str (markdown allowed, may contain bullet lists),"segs":[int]}],"notes":str (limitations/uncertainty)}')
        res = react(ctx, task="custom_analysis", system=f"You are the Insight agent performing a custom analysis of one recording. {GROUND} {lang_rule(lang)} {corrections_hint(ctx.rec_id)}",
                    goal=goal, tools_doc=tool_doc, tool_impl=tool_impl, final_schema=final_schema, max_steps=5,
                    payload={"instruction": instr, "segments": segs_scope, "topics": topics["data"] if topics else None, "lang": lang})
        blocks = []
        for b in res.get("blocks", []):
            refs = [int(i) for i in (b.get("segs") or []) if str(i).lstrip("-").isdigit() and int(i) in by]
            blocks.append({"heading": str(b.get("heading") or ""), "body": str(b.get("body") or ""), "segs": refs, "start": by[refs[0]]["start"] if refs else None})
        if not blocks:
            raise TaskError("The analysis produced no content.", retriable=True)
        variant = stable_hash([instr, tr])
        data = {"instruction": instr, "title": res.get("title") or instr[:60], "blocks": blocks, "notes": res.get("notes") or "", "time_range": tr, "language": lang, "tool_trace": res.get("_trace", [])}
        ctx.tools.call("db_save_artifact", recording_id=ctx.rec_id, kind="custom", data=data, lang=lang, variant=variant, meta={"instruction": instr})
        return {"summary": f"Custom analysis: “{instr[:70]}” → {len(blocks)} section(s) using {len(res.get('_trace', []))} tool call(s)", "artifact": "custom", "variant": variant}

    def _t_search(self, ctx: Ctx, a: dict) -> list[dict]:
        r = ctx.tools.call("vector_search", query=str(a.get("query", "")), recording_ids=[ctx.rec_id], k=int(a.get("k", 6)))
        return [{"seg_start": h["meta"].get("seg_start"), "seg_end": h["meta"].get("seg_end"), "start": h["meta"].get("start"), "text": h["text"][:400]} for h in r["hits"]]

    @staticmethod
    def _t_range(segs: list[dict], a: dict) -> str:
        lo, hi = int(a.get("start_seg", 0)), int(a.get("end_seg", 0))
        return seg_lines([s for s in segs if lo <= s["idx"] <= min(hi, lo + 60)])
