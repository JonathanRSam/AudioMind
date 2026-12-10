from __future__ import annotations

from .. import db
from ..utils import fmt_ts, lang_name


def seg_lines(segs: list[dict], speakers: bool = True, maxlen: int = 0) -> str:
    out = []
    for s in segs:
        t = s["text"] if not maxlen else s["text"][:maxlen]
        sp = f"{s['speaker']}: " if speakers and s.get("speaker") else ""
        unc = " [unclear]" if s.get("uncertain") else ""
        out.append(f"[{s['idx']}|{fmt_ts(s['start'])}] {sp}{t}{unc}")
    return "\n".join(out)


def make_windows(segs: list[dict], max_chars: int) -> list[list[dict]]:
    """Contiguous, non-overlapping windows of consecutive segments (<= max_chars of text each)."""
    wins, cur, n = [], [], 0
    for s in segs:
        L = len(s["text"]) + 14
        if cur and n + L > max_chars:
            wins.append(cur)
            cur, n = [], 0
        cur.append(s)
        n += L
    if cur:
        wins.append(cur)
    return wins


def corrections_hint(rec_id: str) -> str:
    """Terms the user corrected by hand – fed to every downstream prompt so corrections persist."""
    rows = db.q("SELECT old_text, new_text FROM corrections WHERE recording_id=? ORDER BY id DESC LIMIT 30", [rec_id])
    if not rows:
        return ""
    import difflib
    terms = []
    for r in rows:
        a, b = r["old_text"].split(), r["new_text"].split()
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
            if tag in ("replace", "insert") and j2 > j1:
                terms.append(" ".join(b[j1:j2]).strip(".,;:!?"))
    terms = list(dict.fromkeys(t for t in terms if t))[:25]
    return ("The user manually corrected the transcript; these spellings are authoritative: " + ", ".join(terms) + ".") if terms else ""


def feedback_hint(rec_id: str) -> str:
    rows = db.q("SELECT feedback_note FROM chat_messages WHERE recording_id=? AND feedback=-1 AND feedback_note IS NOT NULL AND feedback_note!='' ORDER BY id DESC LIMIT 4", [rec_id])
    return ("Previous user feedback on answers (apply it): " + " | ".join(r["feedback_note"] for r in rows)) if rows else ""


def lang_rule(lang: str | None) -> str:
    return f"Write all natural-language text values in {lang_name(lang)}." if lang else ""


def clamp_idx(v, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(v)))
    except Exception:
        return default


GROUND = ("Ground rules: use ONLY what is said in the transcript. Never invent facts, names, numbers or quotes. "
          "If something is unclear or not stated, leave it out or say so. Segment references are the integer ids shown in [id|time].")


def summary_vkey(variant: str, level: str = "standard", focus: str = "") -> str:
    from ..utils import stable_hash
    return variant if (level in (None, "", "standard") and not (focus or "").strip()) else f"{variant}~{stable_hash([level, (focus or '').strip().lower()], 6)}"
