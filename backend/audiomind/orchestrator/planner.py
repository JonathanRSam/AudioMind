"""Planning: natural-language request → task graph.  An LLM proposes tasks; deterministic rules repair/complete the plan
(prerequisites, ordering, reuse of existing results). A rule-based planner is the fallback when no LLM is available."""
from __future__ import annotations

import json
import re

from .. import db
from ..llm import get_llm
from ..utils import LANGUAGES, fmt_ts, lang_name, norm_lang
from . import tasks as T

PLAN_SYS = """You are the Orchestrator of AudioMind, a multi-agent system that turns audio recordings into structured, multilingual knowledge.
Turn the user's request into the SMALLEST set of tasks that fulfils it. Do not schedule work that is not needed (a transcript-only request must not trigger analysis agents;
a request about one topic should reuse the existing transcript/topics). Missing prerequisites are added automatically, and anything already computed is reused automatically,
so list only what the request itself needs.

TASK TYPES (type: description, params):
{catalog}

RULES
- "full analysis"/"process this recording" ⇒ transcribe, diarize (if speech), topics, insights, summary quick+detailed+sections+takeaways, index, qa_check.
- Translation requests need a target language. If the user did not specify one and no default is known, set "clarification" to a short question and return no tasks.
- "summary in <language>" ⇒ summary task with params.lang (written directly in that language). Translating topics/insights/transcript ⇒ translate_* tasks.
- Questions about specific content, "focus on…", "extract every…", study notes, comparisons, simple explanations ⇒ custom_analysis with the user's instruction (params.instruction).
- Reports/exports ⇒ generate_report (user approval is requested automatically). Include qa_check before reports.
- For music recordings use music_analysis (and translate lyrics if asked); speech-only tasks do not apply.
- Use params.lang as ISO 639-1 codes.
Return ONLY JSON: {{"understanding":str (one sentence, what the user wants),"clarification":null|str,"tasks":[{{"type":str,"params":{{}},"reason":str}}],"cancel":[task keys to cancel]}}"""


def _catalog() -> str:
    return "\n".join(f"- {s.type}: {s.desc} {s.params_doc}" for s in T.SPECS.values())


def recording_state(rec: dict) -> dict:
    arts = db.list_artifacts(rec["id"], with_data=False)
    n = db.q1("SELECT COUNT(*) AS n FROM segments WHERE recording_id=?", [rec["id"]])["n"]
    return {"status": rec["status"], "duration": fmt_ts(rec.get("duration")) if rec.get("duration") else None, "audio_type": rec.get("audio_type"), "language": rec.get("language"),
            "transcript_segments": n, "translations": db.translation_langs(rec["id"]),
            "artifacts": [{"kind": a["kind"], "variant": a["variant"], "lang": a["lang"], "stale": a["stale"]} for a in arts if a["kind"] not in ("notes", "glossary", "qa_report", "export")],
            "default_target_language": db.get_setting("default_target_language"), "output_language": (rec.get("options") or {}).get("output_language")}


def make_plan(rec: dict, request: str, existing: list[dict] | None = None, amendments: list[str] | None = None, fresh_upload: bool = False) -> dict:
    full_request = request + ("".join(f"\nADDITIONAL USER INSTRUCTION (received while working): {a}" for a in (amendments or [])))
    state = recording_state(rec)
    llm = get_llm()
    plan = None
    if llm.has_llm:
        try:
            user = json.dumps({"request": full_request, "recording": state, "current_tasks": [{"key": t["key"], "type": t["type"], "status": t["status"]} for t in (existing or [])]}, ensure_ascii=False)
            plan = llm.json("plan", PLAN_SYS.format(catalog=_catalog()), user, payload={"request": full_request, "rec": rec, "state": state, "fresh": fresh_upload, "existing": existing or []}, max_tokens=1500)
            if not isinstance(plan, dict) or not (isinstance(plan.get("tasks"), list) or plan.get("clarification")):
                raise ValueError("plan has wrong shape")
            plan["source"] = "llm"
        except Exception as e:  # noqa: BLE001
            plan = None
            fallback_reason = f"LLM planning failed ({str(e)[:80]}); using rule-based planner"
    if plan is None:
        plan = rule_plan(rec, full_request, state, fresh_upload)
        plan["source"] = "rules"
        if llm.has_llm:
            plan["fallback_reason"] = fallback_reason
    return plan


# ---------------------------------------------------------------------------------- rule-based planner
FULL = ("full", "complete", "everything", "analy", "process", "overview of the recording", "all of it")


def _langs_in(text: str) -> list[str]:
    found = []
    t = text.lower()
    for code, name in LANGUAGES.items():
        if re.search(rf"\b{re.escape(name.lower())}\b", t) and code not in found:
            found.append(code)
    return found


def rule_plan(rec: dict, request: str, state: dict, fresh: bool = False) -> dict:
    t = request.lower()
    tasks: list[dict] = []
    add = lambda ty, p=None, why="": tasks.append({"type": ty, "params": p or {}, "reason": why})  # noqa: E731
    music = rec.get("audio_type") == "music"
    langs = [l for l in _langs_in(t) if l != rec.get("language") or "translat" in t]
    wants_translate = bool(re.search(r"translat|in (?:" + "|".join(n.lower() for n in LANGUAGES.values()) + r")\b|into\b", t))
    wants_report = bool(re.search(r"report|export|pdf|docx|word document|download", t))
    kw = {
        "topics": r"topic|breakdown|structure|outline|chapter|section|timeline|flow",
        "insights": r"concept|definition|keyword|argument|example|q&a|questions? and answers|action item|recommendation|reference|insight|extract|statistic|takeaway|key point|key information|information",
        "transcript": r"transcript|transcribe|speech to text|captions?|lyrics",
        "summary": r"summar|tl;?dr|overview|gist|brief",
    }
    has = {k: bool(re.search(v, t)) for k, v in kw.items()}
    full = fresh or any(w in t for w in FULL) and not (has["summary"] and not has["topics"] and len(t) < 40)
    if re.search(r"instruction|focus|study notes|simple|explain|compare|every |all the |identify|list |find |why |how |what |who |where |when ", t) and not full:
        pass
    understanding = ""
    if full and not wants_translate or fresh:
        understanding = "Run a full analysis of the recording"
        add("transcribe", {}, "A transcript is needed for everything else")
        if music or rec.get("audio_type") == "mixed":
            add("music_analysis", {}, "Music/mixed audio: use the music analysis path")
        if not music:
            add("diarize", {}, "Label speakers in the transcript")
            add("topics", {}, "Find the structure of the discussion")
            add("insights", {}, "Extract concepts, arguments, examples, Q&A and action items")
            for v in ("quick", "detailed", "sections", "takeaways"):
                add("summary", {"variant": v}, f"{v} summary")
        else:
            add("summary", {"variant": "quick"}, "Quick summary of the lyrics/content")
        add("index", {}, "Make the recording searchable")
        add("qa_check", {}, "Verify the results")
        # a user-supplied instruction on upload (beyond the default request) becomes a custom task
        extra = re.sub(r"^.*?(?:instructions?|focus)[:\s-]*", "", request, flags=re.I | re.S).strip() if re.search(r"instructions?:|focus", request, re.I) else ""
        if extra and len(extra) > 8:
            add("custom_analysis", {"instruction": extra}, "User-provided analysis instruction")
        for l in langs:
            add("translate_transcript", {"lang": l}, "Requested translation")
            add("summary", {"variant": "quick", "lang": l}, "Requested translation")
    else:
        if has["transcript"] and not (has["summary"] or has["topics"] or has["insights"]) and not wants_translate:
            understanding = "Transcribe the recording"
            add("transcribe", {}, "Only the transcript was requested")
        if has["summary"]:
            understanding = understanding or "Summarise the recording"
            level = "brief" if re.search(r"brief|short|quick|tl;?dr", t) else "deep" if re.search(r"detailed|thorough|in depth|in-depth|long|comprehensive", t) else "standard"
            variants = []
            if re.search(r"quick|brief|short|tl;?dr|gist", t): variants.append("quick")
            if re.search(r"detail|thorough|in depth|comprehensive|long", t): variants.append("detailed")
            if re.search(r"section|topic by topic|chapter", t): variants.append("sections")
            if re.search(r"takeaway|key point|lesson", t): variants.append("takeaways")
            variants = variants or ["quick", "detailed"]
            m = re.search(r"focus(?:ing|ed)? (?:specifically )?on ([^.,;]+)", t)
            for v in variants:
                for l in (langs if wants_translate and langs else [None]):
                    p = {"variant": v, "level": level}
                    if m: p["focus"] = m.group(1).strip()
                    if l: p["lang"] = l
                    add("summary", p, "Summary requested")
        if has["topics"] and not (has["summary"] and re.search(r"section-by-section|section by section", t) and False):
            understanding = understanding or "Break the recording into topics"
            add("topics", {}, "Topic breakdown requested")
        if has["insights"]:
            understanding = understanding or "Extract key information"
            add("insights", {}, "Key information requested")
        if wants_translate:
            understanding = "Translate the recording's content"
            target = langs or ([db.get_setting("default_target_language")] if db.get_setting("default_target_language") else [])
            if not target:
                return {"understanding": "Translate the recording, but the target language is not clear", "clarification": "Which language should I translate into?", "tasks": [], "cancel": []}
            objs = []
            if has["transcript"] or not (has["summary"] or has["topics"] or has["insights"]):
                objs.append(("translate_transcript", {}))
            for l in target:
                for ty, p in objs:
                    add(ty, {**p, "lang": l}, "Translation requested")
                if has["topics"]: add("translate_artifact", {"kind": "topics", "lang": l}, "Translate topic breakdown")
                if has["insights"]: add("translate_artifact", {"kind": "insights", "lang": l}, "Translate extracted information")
                if not (has["summary"] or has["topics"] or has["insights"] or has["transcript"]):
                    add("summary", {"variant": "quick", "lang": l}, "Summary in the requested language")
                    add("translate_artifact", {"kind": "topics", "lang": l}, "Translate topic breakdown")
                    add("translate_artifact", {"kind": "insights", "lang": l}, "Translate extracted information")
        if not tasks and not wants_report:
            understanding = "Carry out a custom analysis of the recording"
            add("custom_analysis", {"instruction": request.strip()}, "Free-form instruction")
        elif re.search(r"focus on|extract every|study notes|in simple|simple language|identify all|compare|statistics|numbers", t) and not has["summary"]:
            add("custom_analysis", {"instruction": request.strip()}, "Specific instruction")
        if tasks and any(x["type"] in ("topics", "insights", "summary") for x in tasks):
            add("qa_check", {}, "Verify the results")
    if wants_report:
        understanding = understanding or "Export a report"
        fmt = "docx" if re.search(r"docx|word", t) else "txt" if "txt" in t or "text file" in t else "pdf"
        add("generate_report", {"format": fmt, "lang": (langs[0] if langs else None) or rec.get("language") or "en"}, "Report requested (needs approval)")
    return {"understanding": understanding or "Process the recording", "clarification": None, "tasks": tasks, "cancel": []}


# ---------------------------------------------------------------------------------- plan repair: prerequisites, keys, deps, reuse
def repair(rec: dict, proposed: list[dict], existing: list[dict] | None = None, checkpoint: bool = False) -> list[dict]:
    """Return a list of task dicts (key,type,params,deps,status,reason,origin) ready to be inserted. Existing tasks keep their keys."""
    existing_keys = {t["key"]: t for t in (existing or [])}
    out: dict[str, dict] = {}

    def ensure(ttype: str, params: dict | None, reason: str, origin: str) -> str | None:
        if ttype not in T.SPECS:
            return None
        p = T.normalize(ttype, params, rec)
        if ttype == "translate_artifact" and (not p.get("kind") or not p.get("lang")):
            return None
        if ttype == "translate_transcript" and not norm_lang(p.get("lang")):
            return None
        if ttype in ("translate_transcript", "translate_artifact", "summary") and p.get("lang"):
            p["lang"] = norm_lang(p["lang"])
        key = T.task_key(ttype, p)
        if key in out:
            return key
        if key in existing_keys and existing_keys[key]["status"] in ("done", "running", "pending", "awaiting_approval"):
            return key
        for rt, rp in T.requires(ttype, p, rec):
            ensure(rt, rp, f"Needed by {ttype}", "prerequisite")
        note = T.is_done(ttype, p, rec)
        out[key] = {"key": key, "type": ttype, "agent": T.SPECS[ttype].agent, "title": T.SPECS[ttype].title(p) or ttype, "params": p, "reason": reason, "origin": origin,
                    "status": "skipped" if note else "pending", "result": {"summary": note, "reused": True} if note else None,
                    "requires_approval": T.SPECS[ttype].approval and ttype != "review_transcript", "deps": []}
        return key

    for t in proposed:
        ensure(t.get("type"), t.get("params"), t.get("reason") or "", "plan")
    if checkpoint and "transcribe" in out and out["transcribe"]["status"] != "skipped":
        out["review_transcript"] = {"key": "review_transcript", "type": "review_transcript", "agent": "orchestrator", "title": "Review transcript (checkpoint)", "params": {}, "reason": "You asked to review the transcript before analysis continues",
                                    "origin": "plan", "status": "pending", "result": None, "requires_approval": True, "deps": []}
    # ---- dependencies
    all_keys = {**{k: v for k, v in existing_keys.items()}, **out}
    by_type: dict[str, list[str]] = {}
    for k, t in all_keys.items():
        by_type.setdefault(t["type"], []).append(k)

    def deps_for(t: dict) -> list[str]:
        ty, p = t["type"], t["params"]
        d: list[str] = []
        for rt, rp in T.requires(ty, p, rec):
            rp = T.normalize(rt, rp, rec)
            k = T.task_key(rt, rp)
            if k in all_keys:
                d.append(k)
        if ty in ("topics", "insights", "summary", "custom_analysis", "index", "music_analysis", "diarize", "translate_transcript") and "review_transcript" in all_keys:
            d.append("review_transcript")
        if ty in ("topics", "insights", "summary", "custom_analysis", "index", "music_analysis") and "diarize" in all_keys and ty != "diarize":
            d.append("diarize")
        if ty in ("insights", "summary") and "topics" in all_keys and t["params"].get("variant") != "quick":
            d.append("topics")
        if ty == "index":
            d += [k for k, x in all_keys.items() if x["type"] in T.ANALYSIS_TYPES and k != t["key"]]
        if ty == "qa_check":
            d += [k for k, x in all_keys.items() if x["type"] not in ("qa_check", "generate_report", "index") and k != t["key"]]
        if ty == "generate_report":
            d += [k for k, x in all_keys.items() if x["type"] not in ("generate_report",) and k != t["key"] and x["status"] != "done"]
        return [x for x in dict.fromkeys(d) if x != t["key"]]

    for k, t in out.items():
        t["deps"] = deps_for(t)
    # drop dependency edges that would create cycles (index/qa ordering vs. canonical order)
    order = {ty: i for i, ty in enumerate(T.CANONICAL_ORDER)}
    for k, t in out.items():
        t["deps"] = [d for d in t["deps"] if d not in out or order[out[d]["type"]] < order[t["type"]] or (out[d]["type"] == t["type"] and False)]
    return sorted(out.values(), key=lambda t: (order[t["type"]], t["key"]))
