"""Translation Tool: batch translation with glossary support and strict structural validation."""
from __future__ import annotations

import json

from ..llm import get_llm
from ..llm.base import LLMError
from ..utils import batched, lang_name, script_ratio
from .registry import ToolError, register

SYSTEM = """You are the Translation agent of AudioMind. Translate every item from {src} into {tgt}.
Rules:
- Preserve the exact meaning. Do NOT add, omit, summarise, explain or "improve" anything the speaker said.
- Translate naturally, not word-for-word, but keep numbers, names, units and technical terminology accurate.
- Use the GLOSSARY for terms that already have an agreed translation, and stay consistent with it.
- If an item is ambiguous, idiomatic, garbled or you are not confident, give your best reading and add a short "note" saying why. Otherwise omit "note".
- Items like "[unclear]" must stay as an equivalent marker, never be invented.
- Keep speaker names / labels untouched.
Return ONLY JSON: {{"items":[{{"i":<same id>,"t":"<translation>","note":"<optional uncertainty>"}}],"terms":{{"<source term>":"<target term>"}}}}
"terms" lists up to 8 key terminology choices you made (for consistency across batches)."""


def _batch_call(items: list[dict], src: str, tgt: str, glossary: dict, kind: str, context: list[str], strict: bool = False) -> tuple[dict, dict]:
    llm = get_llm()
    user = json.dumps({"kind": kind, "glossary": glossary, "previous_context": context[-2:], "items": items}, ensure_ascii=False)
    sys_p = SYSTEM.format(src=lang_name(src), tgt=lang_name(tgt))
    if strict:
        sys_p += f"\nYour previous answer was not in {lang_name(tgt)} or lost items. Every item MUST be translated into {lang_name(tgt)}."
    out = llm.json("translate", sys_p, user, payload={"items": items, "tgt": tgt, "src": src, "glossary": glossary}, max_tokens=4096, temperature=0.2)
    res = {}
    for it in (out.get("items") if isinstance(out, dict) else out) or []:
        try:
            res[int(it["i"])] = {"t": str(it.get("t", "")).strip(), "note": (it.get("note") or None)}
        except Exception:
            continue
    return res, (out.get("terms") if isinstance(out, dict) else {}) or {}


@register("translate_text", "Translate a list of texts into a target language with glossary-based terminology consistency; returns per-item translation and uncertainty notes.", "language")
def translate_text(texts: list[str], tgt: str, src: str | None = None, glossary: dict | None = None, kind: str = "segments", max_chars: int = 3500) -> dict:
    glossary = dict(glossary or {})
    results: list[dict | None] = [None] * len(texts)
    context: list[str] = []
    new_terms: dict = {}
    order = [i for i, t in enumerate(texts) if t and t.strip()]
    for i, t in enumerate(texts):
        if not (t and t.strip()):
            results[i] = {"t": t or "", "note": None}
    # batch by size
    batches, cur, size = [], [], 0
    for i in order:
        n = len(texts[i])
        if cur and (size + n > max_chars or len(cur) >= 40):
            batches.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += n
    if cur:
        batches.append(cur)
    for b in batches:
        items = [{"i": i, "text": texts[i]} for i in b]
        try:
            res, terms = _batch_call(items, src or "", tgt, glossary, kind, context)
        except LLMError as e:
            res, terms = {}, {}
            _ = e
        missing = [i for i in b if i not in res or not res[i]["t"]]
        # script sanity check: for non-Latin targets the output must really be in that script
        bad = [i for i in b if i in res and (script_ratio(res[i]["t"], tgt) or 1) < 0.35 and len(texts[i]) > 25]
        retry = list(dict.fromkeys(missing + bad))
        if retry:
            try:
                res2, terms2 = _batch_call([{"i": i, "text": texts[i]} for i in retry], src or "", tgt, glossary, kind, context, strict=True)
                for i, v in res2.items():
                    if v["t"] and (script_ratio(v["t"], tgt) or 1) >= 0.35 or i in missing:
                        res[i] = v
                terms.update(terms2)
            except Exception:
                pass
        for i in b:
            if i in res and res[i]["t"]:
                results[i] = res[i]
            else:
                results[i] = {"t": "", "note": "translation unavailable for this item"}
        for k, v in list(terms.items())[:8]:
            if isinstance(k, str) and isinstance(v, str) and k not in glossary:
                glossary[k] = v
                new_terms[k] = v
        context = [results[i]["t"] for i in b if results[i] and results[i]["t"]][-2:]
    failed = sum(1 for r in results if r and not r["t"] and r.get("note"))
    if failed == len(order) and order:
        raise ToolError("translation failed for every item", transient=False)
    return {"translations": results, "terms": new_terms, "failed": failed}
