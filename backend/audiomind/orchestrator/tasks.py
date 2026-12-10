"""Task catalogue: what the orchestrator can schedule, which agent owns it, what it needs first, and how to tell it has already been done."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .. import db
from ..agents.common import summary_vkey
from ..utils import lang_name, stable_hash

SECTION_PRODUCERS = {
    "overview": ("summary", {"variant": "quick"}), "detailed_summary": ("summary", {"variant": "detailed"}), "section_summaries": ("summary", {"variant": "sections"}),
    "takeaways": ("summary", {"variant": "takeaways"}), "topics": ("topics", {}), "concepts": ("insights", {}), "keywords": ("insights", {}), "arguments": ("insights", {}),
    "examples": ("insights", {}), "qa": ("insights", {}), "references": ("insights", {}), "actions": ("insights", {}), "music": ("music_analysis", {}),
}
ANALYSIS_TYPES = ("topics", "insights", "summary", "music_analysis")


def base_lang(rec: dict) -> str:
    return (rec.get("options") or {}).get("output_language") or rec.get("language") or "en"


@dataclass
class Spec:
    type: str
    agent: str
    desc: str
    params_doc: str = ""
    approval: bool = False
    title: Callable[[dict], str] = lambda p: ""
    key: Callable[[dict], str] | None = None


SPECS: dict[str, Spec] = {}


def _spec(**kw):
    s = Spec(**kw)
    SPECS[s.type] = s
    return s


_spec(type="validate_audio", agent="audio", desc="Inspect and validate the file (FFmpeg), extract metadata, check quality, classify speech vs music.", title=lambda p: "Validate & profile audio")
_spec(type="transcribe", agent="audio", desc="Split long audio into chunks, transcribe with timestamps, detect language, mark unclear parts.", params_doc='{"language"?: ISO code to force}', title=lambda p: "Transcribe audio")
_spec(type="diarize", agent="audio", desc="Separate speakers (experimental acoustic clustering) and label transcript segments.", title=lambda p: "Separate speakers")
_spec(type="music_analysis", agent="audio", desc="Music path: tempo, key, energy, structure (intro/verse/chorus…), mood, lyrics meaning.", title=lambda p: "Analyse music")
_spec(type="topics", agent="structure", desc="Topic & subtopic breakdown with timestamps, transitions, recurring topics and relations.", title=lambda p: "Detect topics & structure")
_spec(type="insights", agent="insight", desc="Extract concepts, arguments, examples, Q&A, references, action items, conclusions, keywords.", title=lambda p: "Extract key information")
_spec(type="summary", agent="insight", desc="Write a summary. variant: quick|detailed|sections|takeaways.", params_doc='{"variant":"quick|detailed|sections|takeaways","level"?:"brief|standard|deep","focus"?:str,"lang"?:ISO}',
      title=lambda p: f"{p.get('variant', 'quick').title()} summary" + (f" ({lang_name(p['lang'])})" if p.get("lang") else "") + (f" · focus: {p['focus']}" if p.get("focus") else ""))
_spec(type="custom_analysis", agent="insight", desc="Free-form analysis following a user instruction (tool-using: search, ranges, numbers, calculator).", params_doc='{"instruction":str,"time_range"?:[start_s,end_s]}',
      title=lambda p: "Custom analysis: " + (p.get("instruction", "")[:60]))
_spec(type="translate_transcript", agent="translation", desc="Translate the whole transcript, keeping timestamps/speakers.", params_doc='{"lang":ISO}', title=lambda p: f"Translate transcript → {lang_name(p.get('lang'))}")
_spec(type="translate_artifact", agent="translation", desc="Translate a structured result (topics, insights, summary, music, custom).", params_doc='{"kind":"topics|insights|summary|music|custom","variant"?:str,"lang":ISO}',
      title=lambda p: f"Translate {p.get('kind')}{'/' + p['variant'] if p.get('variant') else ''} → {lang_name(p.get('lang'))}")
_spec(type="index", agent="retrieval", desc="Chunk transcript + analysis, embed, and store in the vector database for retrieval.", title=lambda p: "Build knowledge base (embeddings)")
_spec(type="qa_check", agent="retrieval", desc="Verify outputs: timestamps, coverage, quote grounding, translation completeness; request repairs.", title=lambda p: "Quality assurance")
_spec(type="generate_report", agent="retrieval", desc="Assemble and export a PDF/DOCX/TXT report (requires user approval).", params_doc='{"sections":[...],"lang":ISO,"format":"pdf|docx|txt"}', approval=True, title=lambda p: f"Export {p.get('format', 'pdf').upper()} report")
_spec(type="review_transcript", agent="orchestrator", desc="Checkpoint: pause so the user can review/correct the transcript before analysis continues.", approval=True, title=lambda p: "Review transcript (checkpoint)")

CANONICAL_ORDER = ["validate_audio", "transcribe", "review_transcript", "diarize", "music_analysis", "topics", "insights", "summary", "index", "custom_analysis", "translate_transcript", "translate_artifact", "qa_check", "generate_report"]


def normalize(ttype: str, params: dict | None, rec: dict) -> dict:
    p = dict(params or {})
    if ttype == "summary":
        p["variant"] = p.get("variant") if p.get("variant") in ("quick", "detailed", "sections", "takeaways") else "quick"
        p["level"] = p.get("level") if p.get("level") in ("brief", "standard", "deep") else "standard"
        p["focus"] = (p.get("focus") or "").strip()
        if not p.get("lang") or p["lang"] == base_lang(rec):
            p.pop("lang", None)
    elif ttype == "translate_artifact":
        p["variant"] = p.get("variant") or ""
        if p.get("kind") == "summary" and not p["variant"]:
            p["variant"] = "quick"
    elif ttype == "generate_report":
        p.setdefault("format", "pdf")
        p.setdefault("sections", ["overview", "detailed_summary", "topics", "takeaways", "qa", "actions"])
        p.setdefault("lang", base_lang(rec))
    elif ttype == "custom_analysis":
        p["instruction"] = (p.get("instruction") or "").strip()
    return p


def task_key(ttype: str, p: dict) -> str:
    if ttype == "summary":
        return f"summary:{summary_vkey(p['variant'], p['level'], p['focus'])}" + (f":{p['lang']}" if p.get("lang") else "")
    if ttype == "translate_transcript":
        return f"translate_transcript:{p.get('lang')}"
    if ttype == "translate_artifact":
        return f"translate:{p.get('kind')}:{p.get('variant') or '-'}:{p.get('lang')}"
    if ttype == "custom_analysis":
        return f"custom:{stable_hash(p.get('instruction'), 6)}"
    if ttype == "generate_report":
        return f"report:{p.get('format')}:{p.get('lang')}"
    return ttype


# ------------------------------------------------------------------ prerequisites
def requires(ttype: str, p: dict, rec: dict) -> list[tuple[str, dict]]:
    if ttype == "transcribe":
        return [("validate_audio", {})]
    if ttype in ("diarize", "index", "topics", "insights", "translate_transcript"):
        return [("transcribe", {})]
    if ttype == "music_analysis":
        return [("validate_audio", {}), ("transcribe", {})]
    if ttype == "summary":
        return [("transcribe", {})] + ([("topics", {})] if p["variant"] == "sections" else [])
    if ttype == "custom_analysis":
        return [("transcribe", {}), ("index", {})]
    if ttype == "translate_artifact":
        k = p.get("kind")
        if k == "summary":
            return [("summary", {"variant": p.get("variant") or "quick"})] if "~" not in (p.get("variant") or "") else []
        if k == "topics": return [("topics", {})]
        if k == "insights": return [("insights", {})]
        if k == "music": return [("music_analysis", {})]
        return []
    if ttype == "generate_report":
        req: list[tuple[str, dict]] = []
        tl = p.get("lang")
        for s in p.get("sections", []):
            if s in SECTION_PRODUCERS:
                t, pp = SECTION_PRODUCERS[s]
                req.append((t, pp))
                if tl and tl != base_lang(rec):
                    kind = {"summary": "summary", "topics": "topics", "insights": "insights", "music_analysis": "music"}[t]
                    req.append(("translate_artifact", {"kind": kind, "variant": pp.get("variant", ""), "lang": tl}))
            elif s in ("transcript",):
                req.append(("transcribe", {}))
            elif s == "translated_transcript":
                req.append(("translate_transcript", {"lang": p.get("translated_lang") or tl}))
        return req
    return []


# ------------------------------------------------------------------ "already done?" – enables reuse instead of recomputation
def is_done(ttype: str, p: dict, rec: dict) -> str | None:
    """Return a human-readable reuse note if the task's output already exists, else None."""
    rid = rec["id"]
    opts = rec.get("options") or {}
    if p.get("force"):
        return None
    if ttype == "validate_audio":
        return "File already validated" if rec.get("audio_profile") and rec.get("duration") else None
    if ttype == "transcribe":
        n = db.q1("SELECT COUNT(*) AS n FROM segments WHERE recording_id=?", [rid])["n"]
        return f"Reusing existing transcript ({n} segments)" if n else ("Reusing earlier result (instrumental, nothing to transcribe)" if opts.get("transcribed") else None)
    if ttype == "diarize":
        return "Speakers already analysed" if opts.get("speaker_method") else None
    if ttype in ("topics", "insights", "music_analysis"):
        kind = "music" if ttype == "music_analysis" else ttype
        a = db.get_artifact(rid, kind, None)
        return f"Reusing existing {kind} analysis" if a and not a["stale"] else None
    if ttype == "summary":
        lang = p.get("lang") or base_lang(rec)
        a = db.get_artifact(rid, "summary", lang, summary_vkey(p["variant"], p["level"], p["focus"]))
        return f"Reusing existing {p['variant']} summary" if a and not a["stale"] else None
    if ttype == "custom_analysis":
        a = [x for x in db.list_artifacts(rid, "custom") if x["variant"] == stable_hash([p["instruction"], p.get("time_range")])]
        return "This analysis was already produced" if a and not a[0]["stale"] else None
    if ttype == "translate_transcript":
        segs = db.q("SELECT id FROM segments WHERE recording_id=? AND kind!='gap'", [rid])
        tr = db.get_translations(rid, p.get("lang"))
        if segs and sum(1 for s in segs if s["id"] in tr and tr[s["id"]]["text"]) >= len(segs):
            return f"Transcript already translated into {lang_name(p.get('lang'))}"
        if p.get("lang") == rec.get("language"):
            return "Recording is already in that language"
        return None
    if ttype == "translate_artifact":
        a = db.get_artifact(rid, p["kind"], p["lang"], p.get("variant") or "")
        if a and not a["stale"]:
            src = [x for x in db.list_artifacts(rid, p["kind"]) if x["variant"] == (p.get("variant") or "") and x["lang"] != p["lang"] and not x["meta"].get("translated_from")]
            if not src or max(x["updated_at"] for x in src) <= a["updated_at"] + 1:
                return f"Already translated into {lang_name(p['lang'])}"
        if a is None and rec.get("language") == p["lang"] and base_lang(rec) == p["lang"]:
            return "Already in that language"
        return None
    if ttype == "index":
        from ..agents.retrieval_agent import RetrievalAgent
        return "Knowledge base is up to date" if opts.get("index_sig") and opts["index_sig"] == RetrievalAgent.signature(rid) else None
    return None
