"""Offline provider – used when no API key is configured.

* Language tasks use deterministic *extractive* heuristics (TextTiling-style topic segmentation, TF-IDF sentence ranking, regex extraction).
  They run entirely locally, are clearly labelled as such in the UI, and cannot translate or write abstractive text.
* Speech-to-text only works for the bundled sample recordings (matched by file hash against ground-truth sidecar files in /samples).
Everything else raises `ProviderUnavailable`, which the agents/orchestrator report to the user instead of faking a result."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .. import config
from ..tools.embeddings import HashEmbedder
from ..utils import STOPWORDS, content_words, detect_lang, fmt_ts, normalize_text, sha1_file, tokenize
from .base import LLM, ProviderUnavailable

SAMPLES = Path(__file__).resolve().parents[3] / "samples"
_emb = HashEmbedder()
_hash_cache: dict[tuple, str] = {}


def _sents(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _cos(a, b):
    return float(a @ b)


class OfflineLLM(LLM):
    kind = "offline"
    label = "Offline mode (no API key)"
    has_llm = False   # → the orchestrator uses its rule-based planner
    has_stt = True    # sample recordings only

    def info(self) -> dict:
        d = super().info()
        d.update({"llm": False, "stt": False, "translation": False, "offline": True, "stt_samples_only": True})
        return d

    # ------------------------------------------------------------------ STT from ground-truth sidecars (bundled samples only)
    def _truth_for(self, source: str) -> dict | None:
        p = Path(source)
        key = (str(p), p.stat().st_mtime if p.exists() else 0)
        if key not in _hash_cache:
            _hash_cache[key] = sha1_file(source)
        digest = _hash_cache[key]
        for d in (SAMPLES, SAMPLES / "generated"):
            idx = d / "index.json"
            if idx.exists():
                m = json.loads(idx.read_text())
                if digest in m:
                    return json.loads((d / m[digest]).read_text())
        return None

    def transcribe(self, path, language=None, prompt=None, hint=None):
        from ..tools import audio
        src = (hint or {}).get("source") or path
        truth = self._truth_for(src)
        if not truth:
            raise ProviderUnavailable("No speech-to-text provider is configured, so this recording cannot be transcribed. "
                                      "Add a free GROQ_API_KEY to the .env file (see README) – only the bundled sample recordings can be transcribed offline.")
        off = float((hint or {}).get("offset") or 0)
        dur = audio.probe(path)["duration"]
        segs = []
        for s in truth["segments"]:
            mid = (s["start"] + s["end"]) / 2
            if off <= mid < off + dur:
                segs.append({"start": max(0.0, s["start"] - off), "end": min(dur, s["end"] - off), "text": s["text"], "avg_logprob": -0.15, "no_speech_prob": 0.01, "compression_ratio": 1.4})
        self.bump(stt_calls=1, stt_seconds=dur)
        self.emit({"kind": "stt", "ms": 5, "model": "sample ground-truth sidecar", "segments": len(segs)})
        return {"language": truth.get("language"), "duration": dur, "segments": segs}

    # ------------------------------------------------------------------ dispatch
    def _complete(self, task, system, user, payload, json_mode, max_tokens, temperature):
        fn = getattr(self, f"_t_{task}", None)
        if fn is None:
            raise ProviderUnavailable(f"The task '{task}' needs an LLM provider (offline mode only supports extractive analysis). Set GROQ_API_KEY in .env.")
        self.bump(llm_calls=1)
        self.emit({"kind": "llm", "task": task, "ms": 3, "model": "offline-heuristics", "tokens_in": None, "tokens_out": None})
        return fn(payload or {})

    # ------------------------------------------------------------------ shared text utilities
    @staticmethod
    def _rank(segs: list[dict], k: int, query: str | None = None) -> list[dict]:
        """Centrality ranking of segments (cosine to the centroid, optionally boosted by a focus query)."""
        if not segs:
            return []
        E = _emb.embed([s["text"] for s in segs])
        c = E.mean(0)
        c /= np.linalg.norm(c) + 1e-9
        score = E @ c
        if query:
            score = score + 1.5 * (E @ _emb.embed([query])[0])
        # mild length prior: very short sentences are rarely informative
        score = score * np.array([min(1.0, len(s["text"].split()) / 8) for s in segs])
        top = sorted(np.argsort(-score)[:k])
        return [segs[i] for i in top]

    @staticmethod
    def _phrases(texts: list[str], k: int = 6, idf: dict | None = None) -> list[str]:
        uni, bi = Counter(), Counter()
        for t in texts:
            toks = [w for w in tokenize(t)]
            cw = [w if (w not in STOPWORDS and not w.isdigit()) else None for w in toks]
            for w in cw:
                if w:
                    uni[w] += 1
            for a, b in zip(cw, cw[1:]):
                if a and b:
                    bi[f"{a} {b}"] += 1
        scored = {}
        for p, c in bi.items():
            if c >= 2:
                scored[p] = c * 2.2 * (idf.get(p.split()[0], 1) if idf else 1)
        for w, c in uni.items():
            scored.setdefault(w, c * (idf.get(w, 1) if idf else 1))
        out = []
        for p, _ in sorted(scored.items(), key=lambda x: -x[1]):
            if not any(p in o or o in p for o in out):
                out.append(p)
            if len(out) >= k:
                break
        return out

    # ------------------------------------------------------------------ topics (TextTiling)
    def _boundaries(self, segs: list[dict], min_len: int, sens: float = 0.5) -> list[int]:
        n = len(segs)
        if n < 2 * min_len:
            return []
        E = _emb.embed([s["text"] for s in segs])
        w = 3
        sims = []
        for i in range(n - 1):
            L = E[max(0, i - w + 1):i + 1].mean(0)
            R = E[i + 1:i + 1 + w].mean(0)
            sims.append(_cos(L / (np.linalg.norm(L) + 1e-9), R / (np.linalg.norm(R) + 1e-9)))
        sims = np.array(sims)
        gaps = np.array([segs[i + 1]["start"] - segs[i]["end"] for i in range(n - 1)])
        med = np.median(gaps) + 1e-3
        depth = np.zeros(n - 1)
        for i in range(n - 1):
            l = sims[max(0, i - 4):i + 1].max()
            r = sims[i:i + 5].max()
            depth[i] = (l - sims[i]) + (r - sims[i]) + (0.55 if gaps[i] > max(2.2 * med, 0.8) else 0)
        thr = depth.mean() + sens * depth.std()
        cuts: list[int] = []
        for i in sorted(range(n - 1), key=lambda j: -depth[j]):
            if depth[i] < thr:
                break
            b = i + 1
            if b >= min_len and n - b >= min_len and all(abs(b - c) >= min_len for c in cuts):
                cuts.append(b)
        return sorted(cuts)

    def _t_topics_map(self, p: dict) -> dict:
        segs = p["segments"]
        cuts = self._boundaries(segs, min_len=4)
        edges = [0] + cuts + [len(segs)]
        parts = [segs[a:b] for a, b in zip(edges, edges[1:])]
        df = Counter(w for part in parts for w in set(content_words(" ".join(s["text"] for s in part))))
        idf = {w: math.log((1 + len(parts)) / (1 + c)) + 1 for w, c in df.items()}
        spans = []
        for part in parts:
            texts = [s["text"] for s in part]
            ph = self._phrases(texts, 6, idf)
            title = (ph[0] if ph else "Discussion").title()
            sums = self._rank(part, 2)
            desc = " ".join(s["text"] for s in self._rank(part, min(4, len(part))))
            subs = []
            if len(part) >= 10:
                sc = self._boundaries(part, 3, 0.2)
                se = [0] + sc + [len(part)]
                for a, b in zip(se, se[1:]):
                    sp = part[a:b]
                    q = self._phrases([s["text"] for s in sp], 1, idf)
                    subs.append({"title": (q[0] if q else "Subtopic").title(), "start_idx": sp[0]["idx"], "summary": self._rank(sp, 1)[0]["text"]})
            else:
                for s in self._rank(part, min(3, len(part))):
                    q = self._phrases([s["text"]], 1, idf)
                    if q and q[0].lower() != title.lower():
                        subs.append({"title": q[0].title(), "start_idx": s["idx"], "summary": s["text"]})
            spans.append({"title": title, "start_idx": part[0]["idx"], "end_idx": part[-1]["idx"], "summary": " ".join(s["text"] for s in sums), "description": desc, "subtopics": subs[:5],
                          "concepts": [x.title() for x in ph[:5]],
                          "arguments": [s["text"] for s in part if re.search(r"\b(argue|disagree|however|others|both sides|point)\b", s["text"], re.I)][:3],
                          "examples": [s["text"] for s in part if re.search(r"for example|for instance|such as|e\.g\.", s["text"], re.I)][:3]})
        return {"spans": spans}

    def _t_topics_merge(self, p: dict) -> dict:
        spans = p["spans"]
        sets = [set(w.lower() for w in s.get("concepts", [])) for s in spans]
        group = list(range(len(spans)))

        def jac(i, j):
            a, b = sets[i], sets[j]
            return len(a & b) / max(1, len(a | b))
        for i in range(1, len(spans)):          # adjacent spans that obviously continue one topic
            if jac(i - 1, i) >= 0.6:
                group[i] = group[i - 1]
        for i in range(len(spans)):             # same subject returning later
            for j in range(i + 2, len(spans)):
                if group[j] == j and jac(i, j) >= 0.5:
                    group[j] = group[i]
        topics: dict[int, list[int]] = {}
        for i, g in enumerate(group):
            topics.setdefault(g, []).append(i)
        out = [{"title": spans[ids[0]]["title"], "span_ids": ids, "summary": spans[ids[0]]["summary"], "description": " ".join(spans[i]["description"] for i in ids)[:900]} for ids in topics.values()]
        rel = [{"from_span": i, "to_span": j, "relation": "shares concepts with"} for i in range(len(spans)) for j in range(i + 1, len(spans)) if group[i] != group[j] and 0 < jac(i, j) < 0.5][:8]
        segs = {s["idx"]: s for s in p["segments"]}
        trans = [{"after_span": i, "cue": f"Pause and change of subject – next part begins “{segs[spans[i + 1]['start_idx']]['text'][:60]}…”"} for i in range(len(spans) - 1)]
        return {"topics": out, "relations": rel, "transitions": trans}

    # ------------------------------------------------------------------ insights (regex extraction)
    def _t_insights_map(self, p: dict) -> dict:
        segs = p["segments"]
        out = {k: [] for k in ("concepts", "arguments", "examples", "qa", "references", "actions", "conclusions", "keywords", "uncertainties")}
        quote = lambda t: " ".join(t.split()[:14])  # noqa: E731
        bad_terms = {"it", "this", "that", "which", "there", "what", "he", "she", "they", "who", "here"}
        for i, s in enumerate(segs):
            t = s["text"]
            base = {"seg": s["idx"], "quote": quote(t)}
            m = re.search(r"(?:^|, |\bthe |\ban? )?([A-Za-z][\w\- ]{2,38}?),? (?:is|are|refers to) (?:a|an|the|made of|called) (.{15,})", t)
            m2 = re.search(r"which we call ([\w\- ]+?)(?:[,.]|$)", t) or re.search(r"called ([\w\- ]+?)(?:[,.]|$)", t)
            if m and m.group(1).strip().lower() not in bad_terms and len(m.group(1).split()) <= 4:
                out["concepts"].append({**base, "term": m.group(1).strip().strip(",").replace("A ", "", 1) if m.group(1).startswith("A ") else m.group(1).strip(), "definition": t})
            elif m2:
                out["concepts"].append({**base, "term": m2.group(1).strip(), "definition": t})
            if re.search(r"\b(argue|disagree|believe|claim|however|others|some researchers|I think|both sides)\b", t, re.I):
                out["arguments"].append({**base, "claim": t, "support": "", "stance": "against" if re.search(r"disagree|not|cannot|however", t, re.I) else "for", "speaker": s.get("speaker")})
            if re.search(r"for example|for instance|such as|e\.g\.", t, re.I):
                out["examples"].append({**base, "example": t, "illustrates": "", "kind": "example"})
            if t.rstrip().endswith("?") or re.search(r"\b(?:question|ask)\b.*\b(?:how|what|why)\b", t, re.I):
                nxt = segs[i + 1]["text"] if i + 1 < len(segs) else None
                unans = (not nxt) or bool(re.search(r"open question|not settle|don't know|do not know|unknown", (nxt or "") + " " + t, re.I)) or bool(re.search(r"open question|not settle", t, re.I))
                if not unans and t.rstrip().endswith("?") is False and i + 1 < len(segs):
                    unans = bool(re.search(r"open question|not settle", nxt, re.I))
                out["qa"].append({**base, "question": t, "answer": None if unans else nxt, "answer_seg": None if unans else segs[i + 1]["idx"]})
                if not t.rstrip().endswith("?") and i + 1 < len(segs) and re.search(r"open question|not settle", segs[i + 1]["text"], re.I):
                    out["qa"][-1]["answer"] = None
            for mm in re.finditer(r"(?<![.!?] )(?<!^)\b([A-Z][a-z]+ [A-Z][a-z]+)\b", t):
                if mm.group(1).split()[0] not in ("Machine", "Neural", "Good", "Thank", "Let", "Pattern", "Doctor") or "Bishop" in mm.group(1):
                    out["references"].append({**base, "text": mm.group(1), "type": "person", "context": t})
            mb = re.search(r"book ([A-Z][\w ]+?) by ([A-Z][a-z]+ [A-Z][a-z]+)", t)
            if mb:
                out["references"].append({**base, "text": f"{mb.group(1)} by {mb.group(2)}", "type": "book", "context": t})
            from ..tools.builtin import _NUM, _WORDNUM
            for mm in list(_NUM.finditer(t)) + list(_WORDNUM.finditer(t)):
                v = mm.group(1).strip()
                if v.lower() not in ("one", "k") and (re.search(r"percent|%|\d|thousand|million|billion|hundred", v, re.I)):
                    out["references"].append({**base, "text": v, "type": "statistic" if re.search(r"percent|%", v) else "figure", "context": t})
            if re.search(r"\b(should|recommend|please|homework|need to|must|make sure|I suggest|my recommendation)\b", t, re.I):
                typ = "task" if re.search(r"please|homework|submit|implement", t, re.I) else "recommendation"
                out["actions"].append({**base, "text": t, "type": typ, "owner": None})
            if re.search(r"\b(to conclude|in conclusion|in summary|overall|to sum up)\b", t, re.I):
                out["conclusions"].append({**base, "text": t})
        out["keywords"] = self._phrases([s["text"] for s in segs], 12)
        return out

    # ------------------------------------------------------------------ summaries (extractive)
    def _check_lang(self, p: dict) -> None:
        if p.get("lang") and p.get("src_lang") and p["lang"] != p["src_lang"]:
            raise ProviderUnavailable("Writing a summary in another language needs an LLM provider (offline mode is extractive only). Set GROQ_API_KEY in .env.")

    def _focus_rank(self, p: dict, k: int) -> list[dict]:
        return self._rank(p["segments"], k, p.get("focus") or None)

    def _t_summary_quick(self, p: dict) -> dict:
        self._check_lang(p)
        segs = p["segments"]
        top = self._focus_rank(p, 4)
        ph = self._phrases([s["text"] for s in segs], 3)
        purpose = next((s["text"] for s in segs[:8] if re.search(r"today|will cover|goal|lecture on|welcome|going to", s["text"], re.I)), top[0]["text"] if top else "")
        return {"headline": (ph[0].title() if ph else "Recording summary"), "overview": " ".join(s["text"] for s in self._focus_rank(p, 3)), "subject": ", ".join(x.title() for x in ph[:3]),
                "purpose": purpose, "key_points": [{"text": s["text"], "seg": s["idx"]} for s in top]}

    def _t_summary_detailed(self, p: dict) -> dict:
        self._check_lang(p)
        segs = p["segments"]
        by = {s["idx"]: s for s in segs}
        topics = (p.get("topics") or {}).get("topics") or []
        secs = []
        per = 3 if p.get("level") != "deep" else 6
        if topics:
            for t in topics:
                part = [s for s in segs if any(o["seg_start"] <= s["idx"] <= o["seg_end"] for o in t["occurrences"])]
                secs.append({"heading": t["title"], "body": " ".join(s["text"] for s in self._rank(part, per, p.get("focus"))), "seg": t["seg_start"]})
        else:
            for a in range(0, len(segs), 12):
                part = segs[a:a + 12]
                secs.append({"heading": f"Part {a // 12 + 1}", "body": " ".join(s["text"] for s in self._rank(part, per)), "seg": part[0]["idx"]})
        concl = [s["text"] for s in segs if re.search(r"\b(to conclude|in conclusion|finally|overall)\b", s["text"], re.I)][:3]
        return {"overview": " ".join(s["text"] for s in self._focus_rank(p, 3)), "sections": secs, "conclusions": concl}

    def _t_summary_takeaways(self, p: dict) -> dict:
        self._check_lang(p)
        segs = p["segments"]
        pri = [s for s in segs if re.search(r"\b(recommend|should|conclude|important|remember|key|matters|always|must|only be as good)\b", s["text"], re.I)]
        pool = (pri + self._focus_rank(p, 6))
        seen, out = set(), []
        for s in pool:
            if s["idx"] not in seen:
                seen.add(s["idx"])
                out.append({"text": s["text"], "why": "", "seg": s["idx"]})
            if len(out) >= 6:
                break
        return {"takeaways": sorted(out, key=lambda x: x["seg"])}

    def _t_summary_section(self, p: dict) -> dict:
        self._check_lang(p)
        t = p["topic"]
        part = [s for s in p["segments"] if any(o["seg_start"] <= s["idx"] <= o["seg_end"] for o in t["occurrences"])]
        return {"summary": " ".join(s["text"] for s in self._rank(part, 3 if p.get("level") != "deep" else 5, p.get("focus")))}

    def _t_summary_notes(self, p: dict) -> dict:
        return {"notes": [{"text": s["text"], "seg": s["idx"]} for s in self._rank(p["segments"], max(3, len(p["segments"]) // 4))]}

    # ------------------------------------------------------------------ QA
    def _t_qa_rewrite(self, p: dict) -> dict:
        q = p["question"]
        hist = [m for m in p.get("history", []) if m["role"] == "user"]
        if hist and re.search(r"\b(it|that|this|those|them|the (?:first|second|third|last) one|more detail|elaborate|explain further)\b", q, re.I) and len(q.split()) < 9:
            q2 = f"{hist[-1]['content']} {q}"
        else:
            q2 = q
        return {"standalone": q2, "queries": [q2], "question_language": detect_lang(q) or "en"}

    def _t_qa_step(self, p: dict) -> dict:
        return {"thought": "Hybrid retrieval already produced candidate passages; judging sufficiency lexically.", "action": "final",
                "final": {"sufficient": bool(p.get("evidence")), "reason": f"{len(p.get('evidence', []))} passages retrieved"}}

    def _t_qa_answer(self, p: dict) -> dict:
        if p.get("answer_lang") and p["answer_lang"] != "en":
            raise ProviderUnavailable("Answering in another language needs an LLM provider (offline mode answers extractively in the recording's language). Set GROQ_API_KEY in .env.")
        qw = set(content_words(p["question"]))
        cands = []
        for e in p["evidence"]:
            for sent in _sents(e["text"]) or [e["text"]]:
                ew = set(content_words(sent))
                rel = len(qw & ew) / max(1, len(qw))
                cands.append((rel, e, sent))
        ranked = [c for c in sorted(cands, key=lambda c: -c[0]) if c[0] >= 0.3]
        cands = ranked[:3]
        if p.get("multi"):   # attribute evidence to every recording that has some
            for c in ranked[3:]:
                if all(x[1]["rec_id"] != c[1]["rec_id"] for x in cands):
                    cands.append(c)
        if not cands:
            return {"found": False, "answer": "The recording does not appear to discuss this – I could not find passages that address the question.", "confidence": "low", "used": [], "notes": "offline extractive mode"}
        cands.sort(key=lambda c: (c[1]["rec_id"], c[1]["start"]))
        lines = [f"- {('**' + e['rec_title'] + '**: ') if p.get('multi') else ''}{sent} [{e['n']}]" for _, e, sent in cands]
        return {"found": True, "answer": "\n".join(lines), "confidence": "high" if cands[0][0] >= 0.6 else "medium", "used": sorted({e["n"] for _, e, _ in cands}),
                "notes": "Extractive answer (offline mode): sentences from the recording are quoted rather than paraphrased."}

    def _t_qa_verify(self, p: dict) -> dict:
        res = []
        for c in p["claims"]:
            cw = set(content_words(re.sub(r"\[\d+\]", "", c["text"])))
            ew = set(content_words(" ".join(c["evidence"])))
            res.append({"i": c["i"], "supported": (len(cw & ew) / max(1, len(cw))) >= 0.5, "reason": "lexical overlap"})
        return {"claims": res}

    def _t_custom_analysis_step(self, p: dict) -> dict:
        step, scratch = p.get("step", 0), p.get("scratch", [])
        instr = p.get("instruction", "")
        done_tools = [s["tool"] for s in scratch]
        wants_num = bool(re.search(r"statistic|number|figure|percent|how many|how much", instr, re.I))
        if step == 0:
            return {"thought": "Search the transcript for passages related to the instruction.", "action": "tool", "tool": "search_transcript", "args": {"query": re.sub(r"^(focus on|extract|identify|find|list|explain)\s+(every|all|the)?\s*", "", instr, flags=re.I)[:160], "k": 8}}
        if step == 1 and wants_num and "find_numbers" not in done_tools:
            return {"thought": "The request is about figures – extract every number.", "action": "tool", "tool": "find_numbers", "args": {}}
        if step == 1 and p.get("topics") and "get_topics" not in done_tools:
            return {"thought": "Check the topic outline to place the evidence.", "action": "tool", "tool": "get_topics", "args": {}}
        blocks, seen = [], set()
        segs = {s["idx"]: s for s in p["segments"]}
        for s in scratch:
            try:
                obs = json.loads(s["obs"])
            except Exception:
                continue
            if s["tool"] == "search_transcript":
                items = []
                for h in obs:
                    a = h.get("seg_start")
                    if a is None or a in seen:
                        continue
                    seen.add(a)
                    items.append(f"- [{fmt_ts(h['start'])}] {h['text'][:300]}")
                    blocks_segs = a
                if items:
                    blocks.append({"heading": "Relevant passages", "body": "\n".join(items), "segs": [h["seg_start"] for h in obs if h.get("seg_start") is not None][:8]})
            elif s["tool"] == "find_numbers":
                items = [f"- **{o['value']}** — “{o['text'][:140]}” [{fmt_ts(o['start'])}]" for o in obs[:25]]
                blocks.append({"heading": "Numbers and figures mentioned", "body": "\n".join(items) or "No figures were found.", "segs": [o["seg"] for o in obs[:25]]})
        if not blocks:
            blocks = [{"heading": "No relevant content", "body": "I could not find passages that relate to this instruction in the recording.", "segs": []}]
        return {"thought": "Enough evidence gathered.", "action": "final", "final": {"title": instr[:70], "blocks": blocks, "notes": "Produced in offline extractive mode: passages are quoted, not interpreted."}}

    # ------------------------------------------------------------------ music
    def _t_music_describe(self, p: dict) -> dict:
        f, structure = p["features"], p["features"]["structure"]
        lyrics, n = p.get("lyrics") or [], len(structure)
        clusters = Counter(s["cluster"] for s in structure)
        rep = [c for c, k in clusters.items() if k >= 2]
        top_energy = {}
        for s in structure:
            top_energy.setdefault(s["cluster"], []).append(s["energy"])
        chorus_c = max(rep, key=lambda c: np.mean(top_energy[c])) if rep else None
        labels = []
        seen_verse = False
        for i, s in enumerate(structure):
            vr = s.get("vocal_ratio")
            has_v = (vr or 0) > 0.15 if vr is not None else None
            if i == 0 and (s["end"] - s["start"]) < 0.2 * f["duration"] and (not has_v):
                lab = "Intro"
            elif i == n - 1 and ((s["end"] - s["start"]) < 0.2 * f["duration"] and s["energy"] < 0.8):
                lab = "Outro"
            elif s["cluster"] == chorus_c:
                lab = "Chorus"
            elif has_v is False and s["energy"] > 0.5:
                lab = "Instrumental"
            elif clusters[s["cluster"]] >= 2:
                lab = "Verse"
            elif 0.45 < s["start"] / f["duration"] < 0.9:
                lab = "Bridge"
            else:
                lab = "Verse"
            labels.append({"i": i, "label": lab, "description": f"{'Repeats earlier material' if clusters[s['cluster']] > 1 else 'Unique section'}; relative energy {s['energy']:.2f}" + (f"; vocals present {vr:.0%} of the time" if vr is not None else "")})
        t = f["tempo_bpm"]
        tags = ["slow" if t < 85 else "mid-tempo" if t < 120 else "fast", "high energy" if np.mean(f["energy_curve"][:60] or [0]) > 0.6 else "moderate energy", "major-key brightness" if f["mode"] == "major" else "minor-key colouring"] if "energy_curve" in f else []
        mood = {"summary": f"Measured tempo ≈ {t:.0f} BPM in {f['key']} (key estimate; relative major/minor keys are easily confused). Spectral brightness ≈ {f['brightness_hz']} Hz.", "tags": tags or ["unclassified"]}
        cues = []
        if f["bass_share"] > 0.4: cues.append("a large share of the energy is below 250 Hz (bass-heavy mix; bass and/or kick drum likely)")
        if f["onset_rate_per_s"] > 3: cues.append("frequent sharp attacks (percussive instrument or drum machine likely)")
        if f["treble_share"] > 0.02: cues.append("noticeable high-frequency content (hi-hats, cymbals or bright synth likely)")
        meaning = None
        if lyrics:
            kws = self._phrases([l["text"] for l in lyrics], 5)
            meaning = {"literal_summary": "Lyrics (as recognised): " + " / ".join(l["text"] for l in lyrics[:4]) + ("…" if len(lyrics) > 4 else ""), "interpretation": "", "themes": [k.title() for k in kws]}
        return {"labels": labels, "mood": mood, "characteristics": [f"Estimated tempo {t:.0f} BPM", f"Key estimate {f['key']}", f"{n} structural sections detected from repetition and energy changes"], "instrument_cues": cues, "meaning": meaning,
                "limitations": ["Offline mode: section names are rule-based (repetition + energy), the interpretation of lyrics needs an LLM.", "Tempo/key are signal estimates and may be wrong for complex material."]}

    def _t_run_eval(self, p: dict) -> dict:
        failed = [t for t in p["tasks"] if t["status"] == "failed"]
        return {"satisfied": not failed, "comment": "All requested tasks completed." if not failed else f"{len(failed)} task(s) failed: " + "; ".join(t["task"] for t in failed)}

    def _t_translate(self, p: dict) -> dict:
        raise ProviderUnavailable("Translation needs a language model. Offline mode cannot translate – add GROQ_API_KEY (free) to the .env file and restart.")
