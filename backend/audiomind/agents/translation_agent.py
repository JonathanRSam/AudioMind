"""Agent 4 – Translation & Language: transcripts, structured analysis, labels, questions; terminology kept consistent via a per-recording glossary."""
from __future__ import annotations

from typing import Any

from .. import db
from ..tools.registry import ToolError
from ..tools.report import LABELS
from ..utils import lang_name, norm_lang
from .base import Agent, Ctx, TaskError

TEXT_KEYS = {"title", "summary", "description", "headline", "overview", "subject", "purpose", "text", "heading", "body", "term", "definition", "claim", "support", "example", "illustrates",
             "question", "answer", "context", "why", "cue", "relation", "literal_summary", "interpretation", "notes", "label", "topic", "relation"}
LIST_KEYS = {"concepts", "arguments", "examples", "conclusions", "uncertainties", "themes", "characteristics", "instrument_cues", "limitations", "tags"}
SKIP_KEYS = {"quote", "instruction", "tool_trace", "energy_curve", "features", "lyrics"}


def collect(obj: Any, out: list, path: str = "") -> None:
    """Collect (container, key, text, path) tuples for every translatable string leaf."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in SKIP_KEYS:
                continue
            if isinstance(v, str) and k in TEXT_KEYS and v.strip():
                out.append((obj, k, v, f"{path}.{k}"))
            elif isinstance(v, list) and k in LIST_KEYS and v and all(isinstance(x, str) for x in v):
                for i, x in enumerate(v):
                    if x.strip():
                        out.append((v, i, x, f"{path}.{k}[{i}]"))
            elif isinstance(v, (dict, list)):
                collect(v, out, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                collect(v, out, f"{path}[{i}]")


class TranslationAgent(Agent):
    id = "translation"
    name = "Translation & Language Agent"
    role = "Translates transcripts and structured analysis, keeps terminology consistent, flags uncertain translations, translates questions."
    handlers = {"translate_transcript": "transcript", "translate_artifact": "artifact", "translate_labels": "labels"}

    # ---------------------------------------------------------------- glossary shared across all translation tasks of a recording
    def _glossary(self, rec_id: str, lang: str) -> dict:
        a = db.get_artifact(rec_id, "glossary", lang, "")
        return dict(a["data"]) if a else {}

    def _save_glossary(self, rec_id: str, lang: str, g: dict) -> None:
        db.save_artifact(rec_id, "glossary", dict(list(g.items())[-80:]), lang, "", {})

    # ---------------------------------------------------------------- transcript
    def transcript(self, ctx: Ctx) -> dict:
        lang = norm_lang(ctx.params.get("lang"))
        if not lang:
            raise TaskError("No target language was given.")
        return self.translate_segments(ctx, None, lang)

    def translate_segments(self, ctx: Ctx, idxs: list[int] | None, lang: str, force: bool = False) -> dict:
        rec = ctx.rec
        segs = ctx.segments()
        if not segs:
            raise TaskError("There is no transcript to translate yet.")
        src = rec.get("language")
        if src == lang and not force:
            return {"summary": f"The recording is already in {lang_name(lang)} – nothing to translate"}
        existing = db.get_translations(ctx.rec_id, lang)
        todo = [s for s in segs if (idxs is None or s["idx"] in idxs) and (force or s["id"] not in existing or not existing[s["id"]]["text"]) and s.get("kind") != "gap"]
        if not todo:
            return {"summary": f"Transcript already translated into {lang_name(lang)} (reused)", "reused": True}
        ctx.handoff("Audio Agent", "Translation Agent", f"{len(todo)} segments with preserved timestamps and speaker labels → {lang_name(lang)}")
        gloss = self._glossary(ctx.rec_id, lang)
        ins = db.get_artifact(ctx.rec_id, "insights", None)
        # translate in slices so partial progress is persisted (a failure later does not lose earlier work)
        done, failed, notes = 0, 0, 0
        slice_n = 60
        for i in range(0, len(todo), slice_n):
            part = todo[i:i + slice_n]
            ctx.progress(i / len(todo))
            res = ctx.tools.call("translate_text", texts=[s["text"] for s in part], tgt=lang, src=src, glossary=gloss, kind="transcript segments")
            rows = []
            for s, r in zip(part, res["translations"]):
                if r and r["t"]:
                    rows.append((s["id"], r["t"], r.get("note")))
                    done += 1
                    notes += 1 if r.get("note") else 0
                else:
                    failed += 1
            db.save_translations(ctx.rec_id, lang, rows)
            gloss.update(res.get("terms") or {})
        self._save_glossary(ctx.rec_id, lang, gloss)
        if failed:
            ctx.warn(f"{failed} segment(s) could not be translated and remain in the original language.")
        if notes:
            ctx.warn(f"{notes} segment(s) carry a translation-uncertainty note.")
        return {"summary": f"Translated {done} segments into {lang_name(lang)}" + (f" · {notes} uncertainty notes" if notes else "") + (f" · {failed} failed" if failed else ""), "translated": done, "failed": failed, "notes": notes}

    # ---------------------------------------------------------------- structured artifacts
    def artifact(self, ctx: Ctx) -> dict:
        p = ctx.params
        lang, kind, variant = norm_lang(p.get("lang")), p.get("kind"), p.get("variant", "")
        if not (lang and kind):
            raise TaskError("Translation needs a target language and an artifact kind.")
        src = self._source(ctx.rec_id, kind, variant, lang)
        if not src:
            raise TaskError(f"The {kind} to translate does not exist yet.")
        if src["lang"] == lang:
            return {"summary": f"{kind} already exists in {lang_name(lang)}"}
        ctx.handoff("Insight/Structure agents", "Translation Agent", f"{kind}{'/' + variant if variant else ''} ({lang_name(src['lang'])}) → {lang_name(lang)}")
        data = _deepcopy(src["data"])
        leaves: list = []
        collect(data, leaves)
        gloss = self._glossary(ctx.rec_id, lang)
        ctx.progress(0.1)
        res = ctx.tools.call("translate_text", texts=[t for _, _, t, _ in leaves], tgt=lang, src=src["lang"], glossary=gloss, kind=f"{kind} (structured analysis)", max_chars=3000)
        unc = []
        failed = 0
        for (cont, key, orig, path), r in zip(leaves, res["translations"]):
            if r and r["t"]:
                cont[key] = r["t"]
                if r.get("note"):
                    unc.append({"path": path, "original": orig[:120], "note": r["note"]})
            else:
                failed += 1
        gloss.update(res.get("terms") or {})
        self._save_glossary(ctx.rec_id, lang, gloss)
        if isinstance(data, dict):
            data["language"] = lang
        ctx.tools.call("db_save_artifact", recording_id=ctx.rec_id, kind=kind, data=data, lang=lang, variant=variant, meta={**src["meta"], "translated_from": src["lang"], "uncertain": unc, "untranslated": failed})
        if failed:
            ctx.warn(f"{failed} text field(s) of the {kind} were left in the original language.")
        if unc:
            ctx.warn(f"{len(unc)} translated field(s) carry an uncertainty note.")
        return {"summary": f"{kind}{'/' + variant if variant else ''} → {lang_name(lang)} ({len(leaves) - failed}/{len(leaves)} fields)" + (f" · {len(unc)} uncertain" if unc else ""), "artifact": kind, "uncertain": len(unc)}

    @staticmethod
    def _source(rec_id: str, kind: str, variant: str, target: str) -> dict | None:
        rec = db.get_recording(rec_id)
        cands = [a for a in db.list_artifacts(rec_id, kind) if a["variant"] == variant]
        if not cands:
            return None
        base = [a for a in cands if not a["meta"].get("translated_from")]
        pool = base or cands
        pool.sort(key=lambda a: (a["lang"] != (rec.get("language") or ""), -a["updated_at"]))
        return pool[0]

    # ---------------------------------------------------------------- labels for reports
    def labels(self, ctx: Ctx) -> dict:
        lang = norm_lang(ctx.params.get("lang"))
        res = self.translate_labels(ctx, lang)
        return {"summary": f"{len(res)} report labels in {lang_name(lang)}"}

    def translate_labels(self, ctx: Ctx, lang: str) -> dict:
        cached = db.get_setting(f"labels:{lang}")
        if cached:
            return cached
        keys = list(LABELS)
        res = ctx.tools.call("translate_text", texts=[LABELS[k] for k in keys], tgt=lang, src="en", kind="short report headings", max_chars=2000)
        out = {k: r["t"] for k, r in zip(keys, res["translations"]) if r and r["t"]}
        db.set_setting(f"labels:{lang}", out)
        return out

    # ---------------------------------------------------------------- used by other agents / API
    def translate_query(self, ctx: Ctx, text: str, src: str | None, tgt: str) -> str:
        try:
            res = ctx.tools.call("translate_text", texts=[text], tgt=tgt, src=src, kind="user question (translate for retrieval; keep names and terms)")
            return res["translations"][0]["t"] or text
        except ToolError:
            return text

    def translate_free_text(self, ctx: Ctx, texts: list[str], tgt: str, src: str | None) -> dict:
        res = ctx.tools.call("translate_text", texts=texts, tgt=tgt, src=src, glossary=self._glossary(ctx.rec_id, tgt), kind="selected passage")
        return res


def _deepcopy(x):
    import json
    return json.loads(json.dumps(x))
