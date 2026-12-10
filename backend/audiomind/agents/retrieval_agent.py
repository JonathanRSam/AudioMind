"""Agent 5 – Knowledge Retrieval & Quality Assurance: indexing, grounded question answering, cross-recording search, output verification, report assembly."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .. import config, db
from ..tools import report as report_tool
from ..tools.registry import ToolError
from ..tools.vector import lexical
from ..utils import detect_lang, fmt_ts, lang_name, normalize_text, quote_supported, script_ratio, stable_hash
from .base import Agent, Ctx, TaskError
from .common import GROUND, corrections_hint, feedback_hint
from .react import react

ANSWER_SYS = """You are the Knowledge & QA agent of AudioMind. Answer the user's question using ONLY the numbered evidence passages from the recording(s).
- Cite the passage numbers like [1] or [2][4] directly after each claim. Every factual sentence needs a citation.
- Separate what is EXPLICITLY said from what you INFER; mark inferences with "(interpretation)".
- If the evidence does not contain the answer, set "found": false and say plainly what the recording does not cover. Never guess or use outside knowledge.
- If sources disagree or the speaker contradicts themselves, say so.
- When several recordings are involved, state which recording ("{title}") each statement comes from.
- Answer in {lang}. Be clear and well organised (short paragraphs or bullet points).
{extra}
Return JSON: {{"found":bool,"answer":str,"confidence":"high"|"medium"|"low","used":[int],"notes":str}}"""

VERIFY_SYS = """You are a strict fact-checker. For each claim, decide whether the cited evidence passages actually support it (paraphrase is fine; new facts are not).
Return JSON: {"claims":[{"i":int,"supported":bool,"reason":str}]}"""


class RetrievalAgent(Agent):
    id = "retrieval"
    name = "Knowledge & QA Agent"
    role = "Builds the searchable knowledge base, retrieves evidence, verifies grounding, checks other agents' outputs and assembles reports."
    handlers = {"index": "index", "qa_check": "qa_check", "generate_report": "report"}

    # =============================================================== indexing
    def index(self, ctx: Ctx) -> dict:
        segs = ctx.segments()
        rec = ctx.rec
        if not segs:
            return {"summary": "No transcript segments to index"}
        topics = db.get_artifact(ctx.rec_id, "topics", None)
        chunks = self.build_chunks(segs, topics["data"] if topics else None, rec.get("language") or "")
        ana, fts_rows = self._analysis_docs(ctx.rec_id)
        chunks += ana
        db.fts_replace(ctx.rec_id, "analysis", fts_rows)
        try:
            r = ctx.tools.call("vector_index", recording_id=ctx.rec_id, chunks=chunks)
            stored = r["indexed"]
            backend = r["backend"]
        except ToolError as e:
            ctx.log("adapt", f"Vector database unavailable ({str(e)[:80]}); falling back to keyword (FTS) retrieval only", level="warn")
            ctx.warn("The vector database is unavailable – questions will use keyword search only until it is restored.")
            stored, backend = 0, "fts-only"
        opts = {**(rec.get("options") or {}), "index_sig": self.signature(ctx.rec_id), "index_backend": backend}
        db.update_recording(ctx.rec_id, options=opts)
        return {"summary": f"{stored} chunks indexed ({sum(1 for c in chunks if c['meta']['kind'] == 'transcript')} transcript + {sum(1 for c in chunks if c['meta']['kind'] == 'analysis')} analysis) · backend {backend}", "chunks": stored}

    @staticmethod
    def signature(rec_id: str) -> str:
        segs = db.q("SELECT idx, text FROM segments WHERE recording_id=? ORDER BY idx", [rec_id])
        arts = [(a["kind"], a["variant"], a["lang"], int(a["updated_at"])) for a in db.list_artifacts(rec_id, with_data=False) if a["kind"] in ("topics", "insights", "summary", "music", "custom")]
        return stable_hash([[s["idx"], s["text"]] for s in segs] + arts, 12)

    @staticmethod
    def build_chunks(segs: list[dict], topics: dict | None, lang: str) -> list[dict]:
        tstart = {}
        if topics:
            for t in topics["topics"]:
                for o in t["occurrences"]:
                    tstart[o["seg_start"]] = t["title"]

        def topic_of(i: int) -> str:
            cur = ""
            if topics:
                for t in topics["topics"]:
                    for o in t["occurrences"]:
                        if o["seg_start"] <= i <= o["seg_end"]:
                            return t["title"]
            return cur

        chunks, cur, n = [], [], 0

        def flush():
            nonlocal cur, n
            if not cur:
                return
            cid = f"c{len(chunks)}"
            text = " ".join(s["text"] for s in cur)
            chunks.append({"id": cid, "text": text, "meta": {"kind": "transcript", "start": cur[0]["start"], "end": cur[-1]["end"], "seg_start": cur[0]["idx"], "seg_end": cur[-1]["idx"],
                                                              "speaker": cur[0].get("speaker") or "", "topic": topic_of(cur[0]["idx"]), "lang": lang}})
            cur, n = [], 0

        for s in segs:
            if s.get("kind") == "gap":
                flush()
                continue
            if cur and (n + len(s["text"]) > 380 or s["idx"] in tstart or s.get("speaker") != cur[-1].get("speaker") or s["end"] - cur[0]["start"] > 35):
                flush()
            cur.append(s)
            n += len(s["text"])
        flush()
        return chunks

    def _analysis_docs(self, rec_id: str) -> tuple[list[dict], list[tuple]]:
        docs, fts = [], []

        def add(kind, text, seg, start, topic=""):
            if not text or seg is None:
                return
            i = len(docs)
            docs.append({"id": f"a{i}", "text": text, "meta": {"kind": "analysis", "item": kind, "seg_start": int(seg), "seg_end": int(seg), "start": start or 0, "end": start or 0, "topic": topic or ""}})
            fts.append((f"{kind}:{i}", start, text))

        base_lang = (db.get_recording(rec_id) or {}).get("language")
        for a in db.list_artifacts(rec_id):
            d = a["data"]
            if a["meta"].get("translated_from") or a["kind"] not in ("topics", "insights", "summary"):
                continue
            if a["kind"] == "topics":
                for t in d["topics"]:
                    add("topic", f"{t['title']}. {t['summary']} {t['description']}", t["seg_start"], t["start"], t["title"])
            elif a["kind"] == "insights":
                for c in d.get("concepts", []): add("concept", f"{c['term']}: {c.get('definition', '')}", c["seg"], c["start"], c.get("topic"))
                for c in d.get("arguments", []): add("argument", f"{c['claim']} {c.get('support', '')}", c["seg"], c["start"], c.get("topic"))
                for c in d.get("examples", []): add("example", f"{c['example']} ({c.get('illustrates', '')})", c["seg"], c["start"], c.get("topic"))
                for c in d.get("qa", []): add("qa", f"Q: {c['question']} A: {c.get('answer') or 'unanswered'}", c["seg"], c["start"], c.get("topic"))
                for c in d.get("references", []): add("reference", f"{c['text']} {c.get('context', '')}", c["seg"], c["start"], c.get("topic"))
                for c in d.get("actions", []): add("action", f"{c['text']}", c["seg"], c["start"], c.get("topic"))
            elif a["kind"] == "summary":
                for k in ("key_points", "takeaways"):
                    for c in d.get(k, []) or []:
                        add("summary", c.get("text", ""), c.get("seg"), c.get("start"))
        return docs, fts

    # =============================================================== question answering
    def ask(self, ctx: Ctx, question: str, recording_ids: list[str], answer_lang: str | None = None, history: list[dict] | None = None, k: int = 8) -> dict:
        t0 = time.time()
        trace: list[dict] = []
        recs = {r: db.get_recording(r) for r in recording_ids}
        recs = {k_: v for k_, v in recs.items() if v}
        if not recs:
            raise TaskError("Recording not found.")
        missing = [r["title"] for r in recs.values() if not db.q1("SELECT 1 AS x FROM segments WHERE recording_id=? LIMIT 1", [r["id"]])]
        if len(missing) == len(recs):
            return self._no_answer("This recording has no transcript yet, so there is nothing to search. Process it first.", answer_lang, trace)
        qlang = detect_lang(question) or "en"
        rec_langs = {r.get("language") or "en" for r in recs.values()}
        answer_lang = answer_lang or qlang
        multi = len(recs) > 1
        titles = {r["id"]: r["title"] for r in recs.values()}
        # 1. understand the question in context (resolve follow-ups) and translate it to the recording language for retrieval
        hist_txt = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in (history or [])[-6:])
        topic_list = []
        for rid in recs:
            tp = db.get_artifact(rid, "topics", None)
            if tp:
                topic_list += [f"{t['title']} ({fmt_ts(t['start'])})" for t in tp["data"]["topics"]]
        rewrite = ctx.llm.json("qa_rewrite",
                               "Rewrite the user's latest question as a standalone search question, resolving references like 'the second one' or 'it' using the conversation and the topic list. "
                               f"Also produce 1-3 short search queries in the recording language ({lang_name(next(iter(rec_langs)))}). Return JSON {{\"standalone\":str,\"queries\":[str],\"question_language\":str(ISO code)}}",
                               f"CONVERSATION:\n{hist_txt or '(none)'}\nTOPICS: {'; '.join(topic_list[:20]) or '(unknown)'}\nQUESTION: {question}",
                               payload={"question": question, "history": history or [], "topics": topic_list}, max_tokens=500)
        standalone = (rewrite.get("standalone") if isinstance(rewrite, dict) else None) or question
        queries = [q for q in (rewrite.get("queries") if isinstance(rewrite, dict) else []) or [] if isinstance(q, str) and q.strip()][:3] or [standalone]
        qlang = (rewrite.get("question_language") if isinstance(rewrite, dict) else None) or qlang
        target_rec_lang = next(iter(rec_langs))
        if qlang and qlang != target_rec_lang and target_rec_lang in {"en"} | set(rec_langs):
            from .translation_agent import TranslationAgent
            ctx.handoff("Knowledge & QA Agent", "Translation Agent", f"translate the {lang_name(qlang)} question into {lang_name(target_rec_lang)} for retrieval")
            tq = TranslationAgent().translate_query(ctx, standalone, qlang, target_rec_lang)
            if tq and tq != standalone:
                queries = [tq] + [q for q in queries if q != standalone][:2]
                trace.append({"step": "translate_query", "from": qlang, "to": target_rec_lang, "text": tq})
        trace.append({"step": "rewrite", "standalone": standalone, "queries": queries})
        # 2. retrieve evidence (hybrid dense + lexical), then let the agent decide whether more is needed (ReAct)
        evidence: dict[str, dict] = {}

        def add_hits(hits: list[dict]) -> int:
            added = 0
            for h in hits:
                m = h["meta"]
                rid = m.get("recording_id")
                if rid not in recs:
                    continue
                a, b = int(m.get("seg_start", 0)), int(m.get("seg_end", 0))
                if m.get("kind") == "analysis":  # always cite the transcript, not the derived analysis
                    b = min(b + 1, a + 3)
                key = f"{rid}:{a}-{b}"
                if any(e["rec_id"] == rid and not (b < e["seg_start"] or a > e["seg_end"]) for e in evidence.values()):
                    continue
                rows = db.q("SELECT * FROM segments WHERE recording_id=? AND idx BETWEEN ? AND ? ORDER BY idx", [rid, a, b])
                if not rows:
                    continue
                evidence[key] = {"rec_id": rid, "rec_title": titles[rid], "seg_start": a, "seg_end": b, "start": rows[0]["start"], "end": rows[-1]["end"],
                                 "speaker": rows[0].get("speaker"), "text": " ".join(r["text"] for r in rows), "topic": m.get("topic") or "", "score": h.get("score", 0), "uncertain": any(r["uncertain"] for r in rows)}
                added += 1
            return added

        def search(q: str, kk: int) -> dict:
            try:
                return ctx.tools.call("vector_search", query=q, recording_ids=list(recs), k=kk)
            except ToolError as e:
                ctx.log("adapt", f"Vector search failed ({str(e)[:80]}); switching to keyword search", level="warn")
                hits = []
                for rank, h in enumerate(lexical(q, list(recs), kk * 2, ("segment",))):
                    try:
                        idx = int(h["ref"])
                    except Exception:
                        continue
                    hits.append({"key": f"{h['recording_id']}:lex{idx}", "text": h["text"], "score": 1 / (60 + rank), "lexical": True,
                                 "meta": {"recording_id": h["recording_id"], "kind": "transcript", "seg_start": idx, "seg_end": idx, "start": h["start"], "end": h["start"]}})
                return {"hits": hits[:kk], "degraded": "keyword search only (vector search unavailable)"}

        for q in queries:
            r = search(q, k)
            if r.get("degraded"):
                ctx.log("adapt", r["degraded"], level="warn")
            add_hits(r["hits"])
        ordered = lambda: sorted(evidence.values(), key=lambda e: -e["score"])[:k + 4]  # noqa: E731

        def tool_search(a: dict):
            r = search(str(a.get("query", "")), int(a.get("k", 6)))
            n = add_hits(r["hits"])
            return {"new_passages": n, "total": len(evidence)}

        def tool_range(a: dict):
            rid = a.get("recording_id") or next(iter(recs))
            if rid not in recs:
                raise ToolError("unknown recording")
            lo, hi = float(a.get("start", 0)), float(a.get("end", 0))
            rows = db.q("SELECT * FROM segments WHERE recording_id=? AND start>=? AND start<=? ORDER BY idx LIMIT 25", [rid, lo, hi])
            if rows:
                add_hits([{"meta": {"recording_id": rid, "kind": "transcript", "seg_start": rows[0]["idx"], "seg_end": rows[-1]["idx"]}, "score": 0.01}])
            return {"segments": len(rows)}

        def tool_topics(a: dict):
            return topic_list[:30]

        gathered = react(ctx, "qa", "You are the retrieval planner of a question-answering agent for audio recordings. Decide whether the evidence retrieved so far is sufficient; if not, search again with different wording, "
                                    "look at a time range, or consult the topic list. Do NOT write the answer yet – use action=final with {\"sufficient\":bool,\"reason\":str} when done.",
                         f"QUESTION: {standalone}\nPASSAGES SO FAR ({len(evidence)}):\n" + "\n".join(f"- [{fmt_ts(e['start'])}] {e['text'][:160]}" for e in ordered()),
                         "search_transcript {query:str,k:int} → adds passages\nget_range {recording_id?:str,start:float,end:float} → adds transcript range (seconds)\nget_topics {} → topic list",
                         {"search_transcript": tool_search, "get_range": tool_range, "get_topics": tool_topics}, '{"sufficient":bool,"reason":str}', max_steps=3,
                         payload={"question": standalone, "evidence": ordered(), "topics": topic_list})
        trace.append({"step": "retrieval_agent", "tool_calls": gathered.get("_trace", []), "sufficient": gathered.get("sufficient"), "reason": gathered.get("reason", "")})
        ev = ordered()
        ev.sort(key=lambda e: (e["rec_id"], e["start"])) if multi else ev.sort(key=lambda e: e["start"])
        for n, e in enumerate(ev, 1):
            e["n"] = n
        trace.append({"step": "evidence", "passages": [{"n": e["n"], "start": e["start"], "rec": e["rec_title"]} for e in ev]})
        if not ev:
            return self._no_answer("I couldn't find anything in the recording that relates to this question.", answer_lang, trace, standalone)
        # 3. generate grounded answer, then 4. verify & (once) revise
        extra = " ".join(x for x in (feedback_hint(next(iter(recs))), corrections_hint(next(iter(recs)))) if x)
        ev_txt = "\n".join(f"[{e['n']}] ({e['rec_title']} · {fmt_ts(e['start'])}–{fmt_ts(e['end'])}{' · ' + e['speaker'] if e['speaker'] else ''}) {e['text']}" for e in ev)
        user = (f"CONVERSATION:\n{hist_txt}\n" if hist_txt else "") + f"QUESTION: {question}\n(standalone: {standalone})\n\nEVIDENCE:\n{ev_txt}"
        sys_p = ANSWER_SYS.format(title="recording title", lang=lang_name(answer_lang), extra=extra)
        res = ctx.llm.json("qa_answer", sys_p, user, payload={"question": standalone, "evidence": ev, "answer_lang": answer_lang, "multi": multi}, max_tokens=1800)
        if not isinstance(res, dict):
            raise TaskError("The model returned an unusable answer.", retriable=True)
        verdict = self._verify_answer(ctx, str(res.get("answer", "")), ev)
        trace.append({"step": "verify", **{k_: verdict[k_] for k_ in ("ratio", "unsupported")}})
        if res.get("found", True) and verdict["unsupported"] and verdict["ratio"] < 1:
            ctx.log("qa", f"{len(verdict['unsupported'])} unsupported claim(s) found in the draft answer – asking the model to revise", level="warn")
            res2 = ctx.llm.json("qa_answer", sys_p + "\nYour previous draft contained claims NOT supported by the evidence: " + " | ".join(verdict["unsupported"][:4]) + "\nRemove or correct them; keep only supported statements.",
                                user, payload={"question": standalone, "evidence": ev, "answer_lang": answer_lang, "multi": multi, "strict": True}, max_tokens=1800)
            if isinstance(res2, dict) and res2.get("answer"):
                res = res2
                verdict = self._verify_answer(ctx, str(res.get("answer", "")), ev)
                trace.append({"step": "revise+verify", "ratio": verdict["ratio"], "unsupported": verdict["unsupported"]})
        answer = str(res.get("answer", "")).strip()
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if int(n) <= len(ev)}) or [int(n) for n in (res.get("used") or []) if str(n).isdigit() and 0 < int(n) <= len(ev)]
        found = bool(res.get("found", True)) and bool(answer)
        cites = [{"n": e["n"], "recording_id": e["rec_id"], "recording_title": e["rec_title"], "seg_start": e["seg_start"], "seg_end": e["seg_end"], "start": e["start"], "end": e["end"],
                  "speaker": e["speaker"], "text": e["text"], "uncertain": e["uncertain"]} for e in ev if e["n"] in used]
        conf = res.get("confidence") if res.get("confidence") in ("high", "medium", "low") else "medium"
        if verdict["unsupported"]:
            conf = "low"
        return {"answer": answer, "found": found, "confidence": conf, "citations": cites, "language": answer_lang, "notes": res.get("notes") or "",
                "grounding": {"ratio": verdict["ratio"], "unsupported": verdict["unsupported"], "uncited": verdict["uncited"]}, "trace": trace, "ms": int((time.time() - t0) * 1000),
                "standalone_question": standalone}

    def _no_answer(self, msg: str, lang: str | None, trace: list, standalone: str | None = None) -> dict:
        return {"answer": msg, "found": False, "confidence": "low", "citations": [], "language": lang, "notes": "", "grounding": {"ratio": 1.0, "unsupported": [], "uncited": []}, "trace": trace, "ms": 0, "standalone_question": standalone}

    def _verify_answer(self, ctx: Ctx, answer: str, ev: list[dict]) -> dict:
        by_n = {e["n"]: e for e in ev}
        answer = re.sub(r"([.!?؟。])\s*((?:\[\d+\]\s*)+)", r" \2\1", answer)  # ". [1]" → " [1]."
        sents = [s.strip() for s in re.split(r"(?<=[.!?؟。])\s+|\n+", answer) if len(s.strip()) > 12]
        claims, uncited = [], []
        for s in sents:
            ns = [int(n) for n in re.findall(r"\[(\d+)\]", s) if int(n) in by_n]
            if ns:
                claims.append({"i": len(claims), "text": s, "evidence": [by_n[n]["text"] for n in ns]})
            elif len(s.split()) >= 6 and not re.search(r"\b(does not|doesn't|not (?:mention|cover|discuss|state)|no information)\b", s, re.I):
                uncited.append(s)
        if not claims:
            return {"ratio": 1.0 if not uncited else 0.5, "unsupported": [], "uncited": uncited}
        try:
            r = ctx.llm.json("qa_verify", VERIFY_SYS, json.dumps(claims, ensure_ascii=False), payload={"claims": claims}, max_tokens=800)
            bad = {int(c["i"]) for c in (r.get("claims") if isinstance(r, dict) else []) if isinstance(c, dict) and c.get("supported") is False}
        except Exception:  # noqa: BLE001
            bad = set()
        uns = [claims[i]["text"] for i in sorted(bad) if i < len(claims)]
        return {"ratio": round(1 - len(bad) / len(claims), 2), "unsupported": uns, "uncited": uncited}

    # =============================================================== library-wide search
    def cross_search(self, query: str, recording_ids: list[str] | None = None, k: int = 24) -> list[dict]:
        r = None
        try:
            from ..tools.registry import REGISTRY
            r = REGISTRY["vector_search"].fn(query=query, recording_ids=recording_ids, k=k)
        except Exception:  # noqa: BLE001
            r = {"hits": []}
        groups: dict[str, dict] = {}
        for h in r["hits"]:
            m = h["meta"]
            rid = m.get("recording_id")
            rec = db.get_recording(rid) if rid else None
            if not rec:
                continue
            a, b = int(m.get("seg_start", 0)), int(m.get("seg_end", 0))
            rows = db.q("SELECT * FROM segments WHERE recording_id=? AND idx BETWEEN ? AND ? ORDER BY idx", [rid, a, min(b, a + 4)])
            if not rows:
                continue
            g = groups.setdefault(rid, {"recording_id": rid, "title": rec["title"], "duration": rec["duration"], "language": rec["language"], "score": 0.0, "matches": [], "summary": None})
            g["score"] += h["score"]
            g["matches"].append({"seg_start": rows[0]["idx"], "start": rows[0]["start"], "end": rows[-1]["end"], "speaker": rows[0].get("speaker"), "text": " ".join(x["text"] for x in rows),
                                 "topic": m.get("topic") or "", "kind": m.get("kind")})
        for g in groups.values():
            s = db.get_artifact(g["recording_id"], "summary", None, "quick")
            g["summary"] = (s["data"].get("headline") or s["data"].get("overview", ""))[:240] if s else None
            seen, uniq = set(), []
            for m in sorted(g["matches"], key=lambda m: m["start"]):
                if m["seg_start"] not in seen:
                    seen.add(m["seg_start"])
                    uniq.append(m)
            g["matches"] = uniq[:6]
        # titles/descriptions/tags also count
        for rec in db.list_recordings(search=query):
            groups.setdefault(rec["id"], {"recording_id": rec["id"], "title": rec["title"], "duration": rec["duration"], "language": rec["language"], "score": 0.0, "matches": [], "summary": None})["score"] += 0.05
        return sorted(groups.values(), key=lambda g: -g["score"])

    # =============================================================== QA checks on other agents' output
    def qa_check(self, ctx: Ctx) -> dict:
        rec = ctx.rec
        segs = ctx.segments()
        issues: list[dict] = []
        metrics: dict = {}
        dur = float(rec.get("duration") or 0)

        def issue(sev, owner, ttype, msg, params=None):
            issues.append({"severity": sev, "owner": owner, "task_type": ttype, "message": msg, "params": params or {}})

        # --- transcript
        if segs:
            speech = [s for s in segs if s.get("kind") != "gap"]
            covered = sum(s["end"] - s["start"] for s in speech)
            gaps = [s for s in segs if s.get("kind") == "gap"]
            unc = sum(1 for s in segs if s["uncertain"])
            mono = all(a["start"] <= b["start"] + 1e-6 for a, b in zip(segs, segs[1:]))
            inrange = all(0 <= s["start"] <= s["end"] <= dur + 2 for s in segs)
            metrics.update({"transcript_segments": len(segs), "transcript_coverage": round(covered / dur, 2) if dur else None, "uncertain_share": round(unc / len(segs), 2), "timestamps_monotonic": mono, "timestamps_in_range": inrange, "gaps": len(gaps)})
            if not (mono and inrange):
                issue("error", "audio", "transcribe", "Transcript timestamps are inconsistent (out of order or beyond the audio duration).")
            if gaps:
                issue("warning", "audio", "transcribe", f"{len(gaps)} part(s) of the audio could not be transcribed.")
            if unc / len(segs) > 0.25:
                issue("warning", "audio", "transcribe", f"{unc} of {len(segs)} segments have low confidence; accuracy may be limited (consider correcting the transcript).")
            if rec["audio_type"] == "speech" and dur and covered / dur < 0.35:
                issue("warning", "audio", "transcribe", f"Only {covered / dur:.0%} of the audio contains recognised speech.")
        # --- topics
        tp = db.get_artifact(ctx.rec_id, "topics", None)
        if tp and segs:
            cov = sum(o["end"] - o["start"] for t in tp["data"]["topics"] for o in t["occurrences"]) / max(1e-6, segs[-1]["end"] - segs[0]["start"])
            metrics["topic_coverage"] = round(cov, 2)
            metrics["topic_count"] = len(tp["data"]["topics"])
            if cov < 0.9:
                issue("error", "structure", "topics", f"Topic breakdown covers only {cov:.0%} of the recording.", {"feedback": "Make sure the topic spans together cover the entire transcript from first to last segment."})
            if len(tp["data"]["topics"]) == 1 and dur > 600:
                issue("warning", "structure", "topics", "Only one topic was found in a long recording; the breakdown may be too coarse.", {"feedback": "Identify finer topic changes; a recording of this length normally has several distinct sections."})
            titles = [normalize_text(t["title"]) for t in tp["data"]["topics"]]
            if len(set(titles)) < len(titles):
                issue("info", "structure", "topics", "Some topic titles are duplicated (recurring topics should be merged).")
        # --- insights
        ins = db.get_artifact(ctx.rec_id, "insights", None)
        if ins:
            st = ins["meta"] or {}
            tot, unv = st.get("total", 0), st.get("unverified", 0)
            metrics["insight_items"], metrics["insight_unverified_share"] = tot, round(unv / tot, 2) if tot else 0
            if tot and unv / tot > 0.4:
                issue("error", "insight", "insights", f"{unv}/{tot} extracted items have quotes that cannot be found in the transcript.", {"feedback": "Every item must include a verbatim quote copied exactly from the transcript."})
            if tot == 0:
                issue("info", "insight", "insights", "No insights could be extracted (the recording may be very short or unclear).")
        # --- summaries: faithfulness spot-check
        checked, bad = 0, 0
        for a in db.list_artifacts(ctx.rec_id, "summary"):
            if a["meta"].get("translated_from"):
                continue
            claims = []
            for key in ("key_points", "takeaways"):
                for it in a["data"].get(key, []) or []:
                    if it.get("seg") is not None and it.get("text"):
                        claims.append(it)
            for c in claims[:5]:
                lo = max(0, c["seg"] - 3)
                ev = " ".join(s["text"] for s in segs[lo:c["seg"] + 4])
                checked += 1
                if not self._claim_supported(ctx, c["text"], ev):
                    bad += 1
            if checked and bad / checked > 0.4:
                issue("error", "insight", "summary", f"{bad}/{checked} spot-checked summary points are not supported by the transcript.", {"variant": a["variant"], "feedback": "Only include points that are explicitly supported by the transcript; remove anything speculative."})
        if checked:
            metrics["summary_spot_checked"], metrics["summary_unsupported"] = checked, bad
        # --- translations
        for lang in db.translation_langs(ctx.rec_id):
            tr = db.get_translations(ctx.rec_id, lang)
            real = [s for s in segs if s.get("kind") != "gap"]
            have = sum(1 for s in real if s["id"] in tr and tr[s["id"]]["text"])
            metrics[f"translation_{lang}_coverage"] = round(have / max(1, len(real)), 2)
            if real and have / len(real) < 0.9:
                issue("error", "translation", "translate_transcript", f"Only {have}/{len(real)} segments were translated into {lang_name(lang)}.", {"lang": lang})
            sample = " ".join(v["text"] for v in list(tr.values())[:30])
            sr = script_ratio(sample, lang)
            if sr is not None and sr < 0.5:
                issue("error", "translation", "translate_transcript", f"The {lang_name(lang)} translation does not appear to be written in that language/script.", {"lang": lang, "force": True})
        score = max(0.0, 1.0 - 0.25 * sum(i["severity"] == "error" for i in issues) - 0.08 * sum(i["severity"] == "warning" for i in issues))
        report = {"issues": issues, "metrics": metrics, "score": round(score, 2), "checked_at": time.time()}
        db.save_artifact(ctx.rec_id, "qa_report", report, "", f"run{ctx.run_id}", {})
        errs = sum(i["severity"] == "error" for i in issues)
        warns = sum(i["severity"] == "warning" for i in issues)
        return {"summary": f"quality {score:.0%} · {errs} error(s), {warns} warning(s)", "issues": issues, "metrics": metrics, "score": score}

    def _claim_supported(self, ctx: Ctx, claim: str, evidence: str) -> bool:
        try:
            r = ctx.llm.json("qa_verify", VERIFY_SYS, json.dumps([{"i": 0, "text": claim, "evidence": [evidence]}], ensure_ascii=False), payload={"claims": [{"i": 0, "text": claim, "evidence": [evidence]}]}, max_tokens=300)
            c = (r.get("claims") if isinstance(r, dict) else None) or []
            return not (c and c[0].get("supported") is False)
        except Exception:  # noqa: BLE001
            return True

    # =============================================================== report assembly
    def report(self, ctx: Ctx) -> dict:
        p = ctx.params
        sections = p.get("sections") or ["overview", "detailed_summary", "topics", "takeaways", "qa", "actions"]
        lang = p.get("lang") or ctx.analysis_lang()
        fmt = (p.get("format") or "pdf").lower()
        labels = None
        rec = ctx.rec
        if lang != "en":
            try:
                from .translation_agent import TranslationAgent
                ctx.handoff("Knowledge & QA Agent", "Translation Agent", f"translate report headings into {lang_name(lang)}")
                labels = TranslationAgent().translate_labels(ctx, lang)
            except Exception as e:  # noqa: BLE001
                ctx.warn(f"Report headings stay in English ({str(e)[:80]})")
        blocks = p.get("blocks") or report_tool.build_blocks(ctx.rec_id, sections, lang, labels, p.get("translated_lang") or lang)
        if not any(b.get("include", True) for b in blocks):
            raise TaskError("The report is empty – none of the selected sections exist yet.")
        out_dir = str(config.settings.data_dir / "exports" / ctx.rec_id)
        res = ctx.tools.call("report_generate", blocks=blocks, fmt=fmt, filename=f"{rec['title']}_{lang}", lang=lang, out_dir=out_dir)
        db.save_artifact(ctx.rec_id, "export", {"path": res["path"], "format": fmt, "lang": lang, "sections": sections, "bytes": res["bytes"]}, lang, f"{fmt}-{int(time.time())}", {})
        return {"summary": f"{fmt.upper()} report ({res['bytes'] // 1024} KB) in {lang_name(lang)}: {Path(res['path']).name}", "path": res["path"], "format": fmt}
