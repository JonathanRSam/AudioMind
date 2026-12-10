from __future__ import annotations

import difflib
import hashlib
import json
import re
import unicodedata
from typing import Any, Iterable, Iterator

LANGUAGES: dict[str, str] = {
    "en": "English", "ar": "Arabic", "hi": "Hindi", "ml": "Malayalam", "ta": "Tamil", "ur": "Urdu",
    "fr": "French", "es": "Spanish", "de": "German", "pt": "Portuguese", "zh": "Chinese", "ja": "Japanese",
    "ko": "Korean", "it": "Italian", "ru": "Russian", "tr": "Turkish", "bn": "Bengali", "te": "Telugu",
    "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi", "kn": "Kannada", "id": "Indonesian", "vi": "Vietnamese",
    "th": "Thai", "nl": "Dutch", "pl": "Polish", "sv": "Swedish", "uk": "Ukrainian", "fa": "Persian",
    "he": "Hebrew", "el": "Greek", "cs": "Czech", "ro": "Romanian", "hu": "Hungarian", "fi": "Finnish",
    "da": "Danish", "no": "Norwegian", "sw": "Swahili", "ms": "Malay", "tl": "Tagalog", "ne": "Nepali",
    "si": "Sinhala", "af": "Afrikaans", "bg": "Bulgarian", "ca": "Catalan", "hr": "Croatian", "sk": "Slovak",
}
RTL = {"ar", "ur", "fa", "he"}
_NAME2CODE = {v.lower(): k for k, v in LANGUAGES.items()}
_NAME2CODE.update({"mandarin": "zh", "farsi": "fa", "castilian": "es", "flemish": "nl", "panjabi": "pa", "chinese (simplified)": "zh",
                   "burmese": "my", "tagalog": "tl", "filipino": "tl", "hebrew": "he", "norwegian": "no", "nynorsk": "no"})


def lang_name(code: str | None) -> str:
    if not code:
        return "the original language"
    return LANGUAGES.get(code.lower().split("-")[0], code)


def norm_lang(value: str | None) -> str | None:
    """Accepts ISO code, English name ('Arabic') or whisper name ('arabic') and returns an ISO-639-1 code."""
    if not value:
        return None
    v = value.strip().lower()
    if v in LANGUAGES:
        return v
    if v in _NAME2CODE:
        return _NAME2CODE[v]
    base = v.split("-")[0].split("_")[0]
    return base if base in LANGUAGES else (base if len(base) in (2, 3) else None)


def fmt_ts(sec: float | None, force_hours: bool = False) -> str:
    if sec is None:
        return "--:--"
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if (h or force_hours) else f"{m:02d}:{s:02d}"


def fmt_range(a: float, b: float) -> str:
    big = max(a, b) >= 3600
    return f"{fmt_ts(a, big)}–{fmt_ts(b, big)}"


def parse_json_loose(text: str) -> Any:
    """Parse JSON out of an LLM reply: strips code fences / prose and repairs common issues."""
    if text is None:
        raise ValueError("empty reply")
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I | re.M).strip()
    for candidate in (t, _slice_json(t)):
        if not candidate:
            continue
        for fix in (lambda s: s, lambda s: re.sub(r",\s*([}\]])", r"\1", s)):
            try:
                return json.loads(fix(candidate))
            except Exception:
                pass
    raise ValueError(f"could not parse JSON from reply: {t[:200]!r}")


def _slice_json(t: str) -> str:
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    if not starts:
        return ""
    s = min(starts)
    closer = "}" if t[s] == "{" else "]"
    e = t.rfind(closer)
    return t[s:e + 1] if e > s else ""


def sha1_file(path: str, limit: int | None = None) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        remaining = limit
        while True:
            n = 1 << 20 if remaining is None else min(1 << 20, remaining)
            b = f.read(n)
            if not b:
                break
            h.update(b)
            if remaining is not None:
                remaining -= len(b)
                if remaining <= 0:
                    break
    return h.hexdigest()


def stable_hash(obj: Any, n: int = 10) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:n]


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    return " ".join(re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE).split())


def quote_supported(quote: str, haystack: str, threshold: float = 0.72) -> bool:
    """Fuzzy check that a quoted snippet really occurs in the haystack (guards against invented quotes)."""
    q, h = normalize_text(quote), normalize_text(haystack)
    if not q:
        return False
    if q in h:
        return True
    qw, hw = q.split(), h.split()
    if len(qw) < 3 or not hw:
        return False
    n = len(qw)
    best = 0.0
    step = max(1, n // 4)
    for i in range(0, max(1, len(hw) - n + 1), step):
        r = difflib.SequenceMatcher(None, qw, hw[i:i + n + 2]).ratio()
        best = max(best, r)
        if best >= threshold:
            return True
    return best >= threshold


def batched(seq: list, n: int) -> Iterator[list]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def dedupe_by(items: Iterable[dict], keyfn, similarity: float = 0.88) -> list[dict]:
    out: list[dict] = []
    keys: list[str] = []
    for it in items:
        k = normalize_text(keyfn(it) or "")
        if not k:
            continue
        dup = None
        for i, kk in enumerate(keys):
            if k == kk or difflib.SequenceMatcher(None, k, kk).ratio() >= similarity:
                dup = i
                break
        if dup is None:
            out.append(it)
            keys.append(k)
        else:  # keep the richer entry
            if len(json.dumps(it, ensure_ascii=False)) > len(json.dumps(out[dup], ensure_ascii=False)):
                out[dup] = {**out[dup], **{k2: v for k2, v in it.items() if v}}
    return out


def script_ratio(text: str, lang: str) -> float | None:
    """Fraction of letters that belong to the expected script for non-Latin languages (None if not applicable)."""
    ranges = {
        "ar": [(0x0600, 0x06FF), (0x0750, 0x077F)], "ur": [(0x0600, 0x06FF)], "fa": [(0x0600, 0x06FF)],
        "hi": [(0x0900, 0x097F)], "mr": [(0x0900, 0x097F)], "ne": [(0x0900, 0x097F)], "ml": [(0x0D00, 0x0D7F)],
        "ta": [(0x0B80, 0x0BFF)], "te": [(0x0C00, 0x0C7F)], "kn": [(0x0C80, 0x0CFF)], "bn": [(0x0980, 0x09FF)],
        "gu": [(0x0A80, 0x0AFF)], "pa": [(0x0A00, 0x0A7F)], "zh": [(0x4E00, 0x9FFF)], "ja": [(0x3040, 0x30FF), (0x4E00, 0x9FFF)],
        "ko": [(0xAC00, 0xD7AF), (0x1100, 0x11FF)], "ru": [(0x0400, 0x04FF)], "uk": [(0x0400, 0x04FF)], "el": [(0x0370, 0x03FF)],
        "he": [(0x0590, 0x05FF)], "th": [(0x0E00, 0x0E7F)],
    }.get(lang)
    if not ranges:
        return None
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return None
    ok = sum(1 for c in letters if any(a <= ord(c) <= b for a, b in ranges))
    return ok / len(letters)


STOPWORDS = set("""a an the and or but if then so of to in on at by for with about as is are was were be been being it its this that these those
i you he she we they me him her us them my your his our their not no yes do does did have has had will would can could should may might
from up down out over under again further once here there when where why how all any both each few more most other some such only own same than too very
just also into through during before after above below between because while what which who whom whose um uh like okay ok well really""".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", (text or "").lower(), flags=re.UNICODE) if len(w) > 1]


def content_words(text: str) -> list[str]:
    return [w for w in tokenize(text) if w not in STOPWORDS and not w.isdigit()]


_LATIN_HINTS = {
    "en": "the and of to is in that it for with this are was on as you be at have not".split(),
    "es": "el la de que y en los las un una es por con para se del al lo como más pero".split(),
    "fr": "le la les de des et est en un une que qui pour dans pas sur au avec ce".split(),
    "de": "der die das und ist nicht ein eine zu den mit von auf für im dem sich auch".split(),
    "pt": "o a os as de que e do da em um uma para com não é se mais por como".split(),
    "it": "il lo la i gli le di che e è un una per con non in del della sono come".split(),
}


def detect_lang(text: str) -> str | None:
    """Cheap script/stop-word language guess for short user questions (the LLM refines it when available)."""
    t = text or ""
    counts = {"ar": 0, "hi": 0, "ml": 0, "ta": 0, "te": 0, "bn": 0, "kn": 0, "gu": 0, "pa": 0, "ru": 0, "el": 0, "he": 0, "th": 0, "ja": 0, "ko": 0, "zh": 0}
    spans = {"ar": [(0x600, 0x6FF)], "hi": [(0x900, 0x97F)], "ml": [(0xD00, 0xD7F)], "ta": [(0xB80, 0xBFF)], "te": [(0xC00, 0xC7F)], "bn": [(0x980, 0x9FF)], "kn": [(0xC80, 0xCFF)],
             "gu": [(0xA80, 0xAFF)], "pa": [(0xA00, 0xA7F)], "ru": [(0x400, 0x4FF)], "el": [(0x370, 0x3FF)], "he": [(0x590, 0x5FF)], "th": [(0xE00, 0xE7F)], "ja": [(0x3040, 0x30FF)],
             "ko": [(0xAC00, 0xD7AF)], "zh": [(0x4E00, 0x9FFF)]}
    for ch in t:
        o = ord(ch)
        for k, rs in spans.items():
            if any(a <= o <= b for a, b in rs):
                counts[k] += 1
    best = max(counts, key=counts.get)
    if counts[best] >= 2:
        if best == "zh" and counts["ja"]:
            return "ja"
        return best
    words = re.findall(r"[a-zà-ÿ]+", t.lower())
    if not words:
        return None
    scores = {k: sum(w in v for w in words) for k, v in _LATIN_HINTS.items()}
    k = max(scores, key=scores.get)
    return k if scores[k] > 0 else "en"
