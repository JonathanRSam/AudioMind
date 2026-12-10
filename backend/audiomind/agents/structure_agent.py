"""Agent 2 – Content Structure & Topic Analysis (map → reduce over transcript windows, validated against the transcript)."""
from __future__ import annotations

import json

from .. import config, db
from ..utils import fmt_ts, lang_name
from .base import Agent, Ctx, TaskError
from .common import GROUND, corrections_hint, lang_rule, make_windows, seg_lines

MAP_SYS = """You are the Content Structure agent of AudioMind. You receive a window of a timestamped transcript.
Divide it into consecutive TOPIC SPANS (a topic = a coherent subject that is discussed for a while; typically one span per several minutes of audio, never one per sentence).
For every span give: a concise title, start_idx and end_idx (segment ids from the transcript), a 1-2 sentence summary, a 3-5 sentence description of what was actually said,
subtopics (title, start_idx, summary), important concepts/terms, key arguments or explanations, and examples mentioned by the speaker.
Spans must be contiguous, in order, and together cover segment ids {lo}..{hi}. {ground}
{lang}
Return JSON: {{"spans":[{{"title":str,"start_idx":int,"end_idx":int,"summary":str,"description":str,"subtopics":[{{"title":str,"start_idx":int,"summary":str}}],"concepts":[str],"arguments":[str],"examples":[str]}}]}}"""

MERGE_SYS = """You are the Content Structure agent of AudioMind. You receive topic spans found in consecutive windows of one recording (ids are span ids).
1. Merge spans that belong to the same topic: adjacent spans that continue one topic across a window boundary, AND non-adjacent spans where the same subject returns later (recurring topic).
2. Give each final topic a title, a 1-2 sentence summary and a 3-6 sentence description (only from the span texts).
3. List relationships between topics (e.g. "builds on", "contrasts with", "applies", "is an example of").
4. For each change of topic between consecutive spans, give a short 'cue' describing the transition (what signalled the change).
{lang}
Return JSON: {{"topics":[{{"title":str,"span_ids":[int],"summary":str,"description":str}}],"relations":[{{"from_span":int,"to_span":int,"relation":str}}],"transitions":[{{"after_span":int,"cue":str}}]}}"""


class StructureAgent(Agent):
    id = "structure"
    name = "Topic Structure Agent"
    role = "Finds topics/subtopics, chronological structure, transitions, recurring subjects and relationships."
    handlers = {"topics": "topics"}

    def topics(self, ctx: Ctx) -> dict:
        segs = ctx.segments()
        if not segs:
            raise TaskError("There is no transcript to analyse yet.")
        lang = ctx.analysis_lang()
        ctx.handoff("Audio Agent", "Topic Structure Agent", f"{len(segs)} timestamped segments ({fmt_ts(segs[-1]['end'])})")
        windows = make_windows(segs, config.settings.window_chars)
        fb = ctx.params.get("feedback") or ""
        hint = " ".join(x for x in (corrections_hint(ctx.rec_id), f"Quality-assurance feedback to address: {fb}" if fb else "") if x)
        spans: list[dict] = []
        for wi, w in enumerate(windows):
            ctx.progress(0.1 + 0.6 * wi / len(windows))
            lo, hi = w[0]["idx"], w[-1]["idx"]
            res = ctx.llm.json("topics_map", MAP_SYS.format(lo=lo, hi=hi, ground=GROUND, lang=lang_rule(lang)) + ("\n" + hint if hint else ""),
                               f"TRANSCRIPT WINDOW {wi + 1}/{len(windows)}:\n{seg_lines(w)}", payload={"segments": w, "lang": lang}, max_tokens=4096)
            got = self._normalize(res.get("spans") if isinstance(res, dict) else res, lo, hi)
            if not got:
                raise TaskError("The model returned no usable topic spans.", retriable=True)
            ctx.log("info", f"window {wi + 1}/{len(windows)}: {len(got)} topic span(s)")
            spans += got
        for i, s in enumerate(spans):
            s["id"] = i
        ctx.progress(0.75)
        compact = [{"id": s["id"], "title": s["title"], "start": fmt_ts(segs[s["start_idx"]]["start"]), "end": fmt_ts(segs[s["end_idx"]]["end"]), "summary": s["summary"], "concepts": s.get("concepts", [])[:6]} for s in spans]
        if len(spans) > 1:
            merged = ctx.llm.json("topics_merge", MERGE_SYS.format(lang=lang_rule(lang)), json.dumps(compact, ensure_ascii=False), payload={"spans": spans, "segments": segs, "lang": lang}, max_tokens=4096)
        else:
            merged = {"topics": [{"title": spans[0]["title"], "span_ids": [0], "summary": spans[0]["summary"], "description": spans[0]["description"]}], "relations": [], "transitions": []}
        art = self._build(spans, merged if isinstance(merged, dict) else {}, segs, lang)
        issues = self._validate(art, segs)
        for m in issues:
            ctx.warn(m)
        ctx.tools.call("db_save_artifact", recording_id=ctx.rec_id, kind="topics", data=art, lang=lang, variant="", meta={"windows": len(windows)})
        rec = ctx.rec
        return {"summary": f"{len(art['topics'])} topics ({sum(1 for t in art['topics'] if len(t['occurrences']) > 1)} recurring) · {len(art['transitions'])} transitions",
                "artifact": "topics", "topics": [t["title"] for t in art["topics"]]}

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _normalize(raw, lo: int, hi: int) -> list[dict]:
        out = []
        for s in raw or []:
            try:
                a, b = int(s.get("start_idx")), int(s.get("end_idx"))
            except Exception:
                continue
            a, b = max(lo, min(hi, a)), max(lo, min(hi, b))
            if b < a:
                a, b = b, a
            subs = []
            for st in s.get("subtopics") or []:
                try:
                    si = max(a, min(b, int(st.get("start_idx", a))))
                except Exception:
                    si = a
                if st.get("title"):
                    subs.append({"title": str(st["title"]).strip(), "start_idx": si, "summary": str(st.get("summary") or "").strip()})
            out.append({"title": str(s.get("title") or "Untitled topic").strip(), "start_idx": a, "end_idx": b, "summary": str(s.get("summary") or "").strip(),
                        "description": str(s.get("description") or "").strip(), "subtopics": subs, "concepts": [str(x) for x in s.get("concepts") or []][:12],
                        "arguments": [str(x) for x in s.get("arguments") or []][:8], "examples": [str(x) for x in s.get("examples") or []][:8]})
        out.sort(key=lambda s: s["start_idx"])
        # make contiguous & covering lo..hi
        fixed: list[dict] = []
        for s in out:
            if fixed and s["start_idx"] <= fixed[-1]["end_idx"]:
                s["start_idx"] = fixed[-1]["end_idx"] + 1
                if s["start_idx"] > s["end_idx"]:
                    continue
            fixed.append(s)
        if fixed:
            fixed[0]["start_idx"] = lo
            for p, n in zip(fixed, fixed[1:]):
                p["end_idx"] = n["start_idx"] - 1
            fixed[-1]["end_idx"] = hi
            for s in fixed:
                for st in s["subtopics"]:
                    st["start_idx"] = max(s["start_idx"], min(s["end_idx"], st["start_idx"]))
        return fixed

    @staticmethod
    def _build(spans: list[dict], merged: dict, segs: list[dict], lang: str) -> dict:
        by_id = {s["id"]: s for s in spans}
        groups, assigned = [], set()
        for g in merged.get("topics") or []:
            ids = [i for i in (g.get("span_ids") or []) if isinstance(i, int) and i in by_id and i not in assigned]
            if ids:
                assigned.update(ids)
                groups.append({"ids": sorted(ids), "title": g.get("title"), "summary": g.get("summary"), "description": g.get("description")})
        for s in spans:  # anything the model forgot becomes its own topic
            if s["id"] not in assigned:
                groups.append({"ids": [s["id"]], "title": s["title"], "summary": s["summary"], "description": s["description"]})
        groups.sort(key=lambda g: g["ids"][0])
        span_topic: dict[int, str] = {}
        topics = []
        for n, g in enumerate(groups, 1):
            tid = f"t{n}"
            ss = [by_id[i] for i in g["ids"]]
            for i in g["ids"]:
                span_topic[i] = tid
            occ = [{"start": segs[s["start_idx"]]["start"], "end": segs[s["end_idx"]]["end"], "seg_start": s["start_idx"], "seg_end": s["end_idx"]} for s in ss]
            subs, seen = [], set()
            for s in ss:
                for st in s["subtopics"]:
                    if st["title"].lower() not in seen:
                        seen.add(st["title"].lower())
                        subs.append({"title": st["title"], "summary": st["summary"], "seg": st["start_idx"], "start": segs[st["start_idx"]]["start"]})
            uniq = lambda key: list(dict.fromkeys(x for s in ss for x in s.get(key, [])))[:14]  # noqa: E731
            topics.append({"id": tid, "title": g["title"] or ss[0]["title"], "summary": g["summary"] or ss[0]["summary"], "description": g["description"] or " ".join(s["description"] for s in ss),
                           "subtopics": subs, "concepts": uniq("concepts"), "arguments": uniq("arguments"), "examples": uniq("examples"),
                           "start": occ[0]["start"], "end": occ[0]["end"], "seg_start": occ[0]["seg_start"], "seg_end": occ[0]["seg_end"], "occurrences": occ, "related": []})
        tmap = {t["id"]: t for t in topics}
        for r in merged.get("relations") or []:
            try:
                a, b = span_topic[int(r["from_span"])], span_topic[int(r["to_span"])]
            except Exception:
                continue
            if a != b and not any(x["id"] == b for x in tmap[a]["related"]):
                tmap[a]["related"].append({"id": b, "title": tmap[b]["title"], "relation": str(r.get("relation") or "related to")})
                if not any(x["id"] == a for x in tmap[b]["related"]):
                    tmap[b]["related"].append({"id": a, "title": tmap[a]["title"], "relation": str(r.get("relation") or "related to")})
        cues = {int(t["after_span"]): str(t.get("cue") or "") for t in merged.get("transitions") or [] if isinstance(t, dict) and str(t.get("after_span", "")).lstrip("-").isdigit()}
        transitions = []
        for a, b in zip(spans, spans[1:]):
            ta, tb = span_topic[a["id"]], span_topic[b["id"]]
            if ta != tb:
                transitions.append({"at": segs[b["start_idx"]]["start"], "seg": b["start_idx"], "from": ta, "to": tb, "cue": cues.get(a["id"], "")})
        return {"topics": topics, "transitions": transitions, "recurring": [{"topic_id": t["id"], "title": t["title"], "occurrences": len(t["occurrences"])} for t in topics if len(t["occurrences"]) > 1],
                "language": lang, "segment_count": len(segs)}

    @staticmethod
    def _validate(art: dict, segs: list[dict]) -> list[str]:
        msgs = []
        cov = sum(o["end"] - o["start"] for t in art["topics"] for o in t["occurrences"])
        total = segs[-1]["end"] - segs[0]["start"]
        if total > 0 and cov / total < 0.9:
            msgs.append(f"Topic coverage is only {cov / total:.0%} of the recording.")
        for t in art["topics"]:
            if not t["title"].strip():
                msgs.append("A topic has an empty title.")
        return msgs
