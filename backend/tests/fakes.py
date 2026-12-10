"""Test double: the offline provider plus a *deterministic* translation capability, so translation pipelines can be tested without a network."""
from audiomind.llm.offline import OfflineLLM


class ScriptedLLM(OfflineLLM):
    kind = "scripted"
    has_llm = False

    def info(self):
        d = super().info()
        d.update({"translation": True, "llm": True})
        return d

    def _check_lang(self, p):  # allow summaries in other languages
        return None

    def _t_translate(self, p):
        tgt = p["tgt"]
        items = []
        for it in p["items"]:
            row = {"i": it["i"], "t": f"[{tgt}] {it['text']}"}
            if "Honestly" in it["text"]:
                row["note"] = "idiomatic phrase – literal meaning kept"
            items.append(row)
        return {"items": items, "terms": {"machine learning": f"{tgt}:ml"}}

    def _t_qa_answer(self, p):
        p = dict(p)
        lang = p.pop("answer_lang", None)
        out = super()._t_qa_answer({**p, "answer_lang": None})
        if lang and lang != "en":
            out["answer"] = f"[{lang}] " + out["answer"]
        return out
