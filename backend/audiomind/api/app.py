"""FastAPI application: REST API + static frontend."""
from __future__ import annotations

import json
import logging
import mimetypes
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from .. import config, db, service
from ..agents import AGENT_INFO, AGENTS
from ..agents.base import Ctx, TaskError
from ..llm import get_llm
from ..llm.base import LLMError, ProviderUnavailable, TransientError
from ..orchestrator import runtime
from ..tools import audio, builtin  # noqa: F401
from ..tools import report as report_tool
from ..tools.embeddings import get_embedder
from ..tools.registry import FAULTS, REGISTRY, ToolBox
from ..tools.transcript_view import paragraphs
from ..utils import LANGUAGES, RTL, lang_name, norm_lang

log = logging.getLogger("audiomind")
ROOT = config.ROOT
DIST = ROOT / "frontend" / "dist"
SAMPLES = ROOT / "samples"

app = FastAPI(title="AudioMind", version="1.0.0")


@app.middleware("http")
async def _access_password(request, call_next):
    """Optional shared password for public deployments: set AUDIOMIND_ACCESS_PASSWORD (browser shows a login prompt; any username)."""
    import base64
    import hmac
    import os
    pw = os.environ.get("AUDIOMIND_ACCESS_PASSWORD", "")
    if pw and request.url.path != "/api/ping":
        ok = False
        h = request.headers.get("authorization", "")
        if h.lower().startswith("basic "):
            try:
                ok = hmac.compare_digest(base64.b64decode(h[6:]).decode("utf-8", "ignore").partition(":")[2], pw)
            except Exception:  # noqa: BLE001
                ok = False
        if not ok:
            return Response("Password required", status_code=401, headers={"WWW-Authenticate": 'Basic realm="AudioMind"'})
    return await call_next(request)


@app.get("/api/ping", include_in_schema=False)
def ping() -> dict:
    return {"ok": True}
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def _startup() -> None:
    db.q("SELECT 1")
    runtime.recover()
    for f in (config.settings.data_dir / "tmp").glob("*"):  # clean leftovers from interrupted uploads/probes
        try:
            f.unlink() if f.is_file() else shutil.rmtree(f)
        except Exception:
            pass


def _rec_or_404(rid: str) -> dict:
    r = db.get_recording(rid)
    if not r:
        raise HTTPException(404, "Recording not found")
    return r


def _public_rec(r: dict) -> dict:
    out = {k: v for k, v in r.items() if k not in ("stored_path",)}
    out["has_audio"] = True
    run = db.q1("SELECT id, status FROM runs WHERE recording_id=? ORDER BY id DESC LIMIT 1", [r["id"]])
    out["latest_run"] = run
    out["language_name"] = lang_name(r.get("language")) if r.get("language") else None
    out["rtl"] = (r.get("language") in RTL)
    return out


# ============================================================ meta
@app.get("/api/health")
def health() -> dict:
    llm = get_llm()
    emb = get_embedder()
    return {"ok": True, "ffmpeg": audio.ffmpeg_available(), "provider": llm.info(), "embeddings": emb.id, "tools": sorted(REGISTRY), "faults_enabled": config.settings.debug_faults,
            "limits": {"max_upload_mb": config.settings.max_upload_mb, "max_duration_h": config.settings.max_duration_s / 3600, "chunk_seconds": config.settings.chunk_seconds},
            "extensions": sorted(audio.SUPPORTED_EXT), "agents": AGENT_INFO, "preferences": db.get_setting("preferences", {})}


@app.get("/api/languages")
def languages() -> list[dict]:
    return [{"code": c, "name": n, "rtl": c in RTL} for c, n in LANGUAGES.items()]


@app.put("/api/preferences")
def set_prefs(body: dict = Body(...)) -> dict:
    prefs = {**db.get_setting("preferences", {}), **{k: v for k, v in body.items() if k in ("default_target_language", "summary_level", "answer_language")}}
    db.set_setting("preferences", prefs)
    if prefs.get("default_target_language"):
        db.set_setting("default_target_language", prefs["default_target_language"])
    return prefs


# ============================================================ recordings
def _stage_upload(file: UploadFile) -> str:
    tmp = config.settings.data_dir / "tmp" / f"up_{uuid.uuid4().hex}"
    limit = config.settings.max_upload_mb * 1024 * 1024
    n = 0
    with open(tmp, "wb") as f:
        while chunk := file.file.read(1 << 20):
            n += len(chunk)
            if n > limit:
                f.close()
                tmp.unlink(missing_ok=True)
                raise HTTPException(413, f"The file is larger than the {config.settings.max_upload_mb} MB limit.")
            f.write(chunk)
    return str(tmp)


def build_request(instructions: str | None, target_language: str | None) -> str:
    req = "Analyze this recording fully."
    if instructions and instructions.strip():
        req += f" Additional instructions: {instructions.strip()}"
    if target_language:
        req += f" Also translate the transcript, topics, key information and summary into {lang_name(target_language)}."
    return req


@app.post("/api/recordings")
def upload(file: UploadFile = File(...), title: str = Form(""), instructions: str = Form(""), target_language: str = Form(""), output_language: str = Form(""),
           pause_for_review: bool = Form(False), auto_process: bool = Form(True), folder_id: str = Form(""), language: str = Form("")) -> dict:
    tmp = _stage_upload(file)
    try:
        opts = {k: v for k, v in {"output_language": norm_lang(output_language), "language": norm_lang(language), "instructions": instructions or None, "target_language": norm_lang(target_language)}.items() if v}
        rid = service.ingest_file(tmp, file.filename or "recording", title or None, opts, folder_id or None)
    except service.IngestError as e:
        raise HTTPException(422, str(e)) from e
    finally:
        Path(tmp).unlink(missing_ok=True)
    run = None
    if auto_process:
        run = runtime.start_run(rid, build_request(instructions, norm_lang(target_language)), {"fresh": True, "checkpoint": pause_for_review})
    return {"recording": _public_rec(db.get_recording(rid)), "run": run}


@app.get("/api/recordings")
def list_recs(q: str = "", folder: str | None = None, status: str | None = None, language: str | None = None, min_duration: float | None = None, max_duration: float | None = None,
              since: float | None = None, until: float | None = None, tag: str | None = None, audio_type: str | None = None) -> list[dict]:
    rows = db.list_recordings(q, folder, status, language, min_duration, max_duration, since, until, tag, audio_type)
    out = []
    for r in rows:
        p = _public_rec(r)
        s = db.get_artifact(r["id"], "summary", None, "quick")
        p["headline"] = (s["data"].get("headline") or s["data"].get("overview", "")[:140]) if s else None
        out.append(p)
    return out


@app.get("/api/recordings/{rid}")
def get_rec(rid: str) -> dict:
    r = _rec_or_404(rid)
    p = _public_rec(r)
    p["segment_count"] = db.q1("SELECT COUNT(*) AS n FROM segments WHERE recording_id=?", [rid])["n"]
    p["translations"] = db.translation_langs(rid)
    p["artifacts"] = [{"kind": a["kind"], "variant": a["variant"], "lang": a["lang"], "stale": a["stale"]} for a in db.list_artifacts(rid, with_data=False) if a["kind"] not in ("notes", "glossary")]
    return p


@app.patch("/api/recordings/{rid}")
def patch_rec(rid: str, body: dict = Body(...)) -> dict:
    r = _rec_or_404(rid)
    f = {k: body[k] for k in ("title", "description", "tags", "folder_id") if k in body}
    if "title" in f:
        f["title"] = str(f["title"]).strip()[:200] or r["title"]
    if "tags" in f:
        f["tags"] = [str(t).strip()[:30] for t in f["tags"] if str(t).strip()][:12]
    if "folder_id" in f and not f["folder_id"]:
        f["folder_id"] = None
    if "output_language" in body:
        f["options"] = {**r["options"], "output_language": norm_lang(body["output_language"])}
    db.update_recording(rid, **f)
    return _public_rec(db.get_recording(rid))


@app.delete("/api/recordings/{rid}")
def delete_rec(rid: str) -> dict:
    _rec_or_404(rid)
    service.delete_recording(rid)
    return {"deleted": rid}


@app.get("/api/recordings/{rid}/audio")
def get_audio(rid: str) -> FileResponse:
    r = _rec_or_404(rid)
    p = Path(r["stored_path"])
    if not p.exists():
        raise HTTPException(404, "Audio file missing")
    mt = mimetypes.guess_type(p.name)[0] or "audio/mpeg"
    if p.suffix.lower() in (".m4a", ".aac"):
        mt = "audio/mp4" if p.suffix.lower() == ".m4a" else "audio/aac"
    return FileResponse(p, media_type=mt, filename=p.name, content_disposition_type="inline")


@app.get("/api/recordings/{rid}/waveform")
def waveform(rid: str, bins: int = 1000) -> dict:
    r = _rec_or_404(rid)
    cache = config.settings.data_dir / "peaks" / f"{rid}.json"
    if cache.exists():
        return {"peaks": json.loads(cache.read_text())}
    try:
        peaks = audio.waveform_peaks(r["stored_path"], max(100, min(bins, 4000)))
    except audio.AudioError as e:
        raise HTTPException(500, str(e)) from e
    cache.write_text(json.dumps(peaks))
    return {"peaks": peaks}


# ============================================================ transcript
@app.get("/api/recordings/{rid}/transcript")
def transcript(rid: str, lang: str | None = None) -> dict:
    r = _rec_or_404(rid)
    segs = db.get_segments(rid)
    tr = db.get_translations(rid, lang) if lang and lang != r.get("language") else {}
    topics = db.get_artifact(rid, "topics", None)
    tstarts: dict[int, dict] = {}
    if topics:
        for t in topics["data"]["topics"]:
            for o in t["occurrences"]:
                tstarts[o["seg_start"]] = {"id": t["id"], "title": t["title"]}
    for s in segs:
        t = tr.get(s["id"])
        s["translation"] = t["text"] if t else None
        s["translation_note"] = t["note"] if t else None
    paras = paragraphs(segs, set(tstarts))
    return {"language": r.get("language"), "segments": segs, "paragraphs": [{k: v for k, v in p.items() if k != "segments"} for p in paras], "topic_starts": {str(k): v for k, v in tstarts.items()},
            "translations": db.translation_langs(rid), "speakers": sorted({s["speaker"] for s in segs if s.get("speaker")}), "stale": r["stale"]}


@app.patch("/api/recordings/{rid}/segments/{idx}")
def correct(rid: str, idx: int, body: dict = Body(...)) -> dict:
    _rec_or_404(rid)
    try:
        return service.correct_segment(rid, idx, str(body.get("text", "")))
    except KeyError:
        raise HTTPException(404, "Segment not found")


@app.post("/api/recordings/{rid}/speakers")
def rename_speaker(rid: str, body: dict = Body(...)) -> dict:
    r = _rec_or_404(rid)
    old, new = str(body.get("from", "")), str(body.get("to", "")).strip()[:40]
    if not old or not new:
        raise HTTPException(400, "Both names are required")
    db.x("UPDATE segments SET speaker=? WHERE recording_id=? AND speaker=?", [new, rid, old])
    db.update_recording(rid, speakers={**r["speakers"], old: new})
    return {"renamed": [old, new]}


# ============================================================ artifacts
@app.get("/api/recordings/{rid}/artifacts")
def artifacts(rid: str) -> dict:
    r = _rec_or_404(rid)
    out: dict[str, Any] = {"summary": {}, "topics": {}, "insights": {}, "music": {}, "custom": [], "qa_report": None, "exports": [], "base_language": r.get("language")}
    for a in db.list_artifacts(rid):
        k, d = a["kind"], {"data": a["data"], "meta": a["meta"], "stale": a["stale"], "updated_at": a["updated_at"]}
        if k == "summary":
            out["summary"].setdefault(a["variant"], {})[a["lang"]] = d
        elif k in ("topics", "insights", "music"):
            out[k][a["lang"]] = d
        elif k == "custom":
            out["custom"].append({**d, "variant": a["variant"], "lang": a["lang"]})
        elif k == "qa_report":
            if not out["qa_report"] or a["updated_at"] > out["qa_report"]["updated_at"]:
                out["qa_report"] = d
        elif k == "export":
            out["exports"].append({**a["data"], "id": a["id"], "created_at": a["updated_at"]})
    return out


@app.post("/api/recordings/{rid}/translate-selection")
def translate_selection(rid: str, body: dict = Body(...)) -> dict:
    r = _rec_or_404(rid)
    lang = norm_lang(body.get("lang"))
    if not lang:
        raise HTTPException(400, "Choose a target language")
    ctx = _adhoc_ctx(rid, "translation")
    ta = AGENTS["translation"]
    try:
        if body.get("seg_idxs"):
            res = ta.translate_segments(ctx, [int(i) for i in body["seg_idxs"]], lang, force=bool(body.get("force")))
            tr = db.get_translations(rid, lang)
            segs = {s["idx"]: s for s in db.get_segments(rid)}
            return {**{k: v for k, v in res.items()}, "items": [{"idx": i, "text": tr.get(segs[i]["id"], {}).get("text"), "note": tr.get(segs[i]["id"], {}).get("note")} for i in map(int, body["seg_idxs"]) if i in segs]}
        texts = [str(t) for t in body.get("texts", []) if str(t).strip()][:60]
        if not texts:
            raise HTTPException(400, "Nothing to translate")
        res = ta.translate_free_text(ctx, texts, lang, r.get("language"))
        return {"items": [{"text": x["t"], "note": x.get("note")} for x in res["translations"]]}
    except (ProviderUnavailable, LLMError, TransientError, TaskError) as e:
        raise HTTPException(503, str(e)) from e
    except Exception as e:  # tool errors
        raise HTTPException(503, str(e)) from e


# ============================================================ runs / orchestration
@app.post("/api/recordings/{rid}/runs")
def new_run(rid: str, body: dict = Body(...)) -> dict:
    _rec_or_404(rid)
    req = str(body.get("request", "")).strip()
    if not req:
        raise HTTPException(400, "Tell AudioMind what you would like to do.")
    return runtime.start_run(rid, req, {"checkpoint": bool(body.get("checkpoint"))})


@app.post("/api/recordings/{rid}/reanalyze")
def reanalyze(rid: str) -> dict:
    _rec_or_404(rid)
    tasks = service.reanalysis_tasks(rid)
    db.x("UPDATE artifacts SET stale=0 WHERE recording_id=? AND kind IN ('qa_report','export','glossary')", [rid])
    return runtime.start_run(rid, "Re-analyse the recording using my transcript corrections", {"preplanned": tasks, "understanding": "Re-run the analyses that depend on the corrected transcript (incremental translation: only changed segments)"})


@app.post("/api/recordings/{rid}/retry")
def retry(rid: str) -> dict:
    _rec_or_404(rid)
    last = db.q1("SELECT id FROM runs WHERE recording_id=? AND status IN ('failed','completed_with_errors') ORDER BY id DESC LIMIT 1", [rid])
    if not last:
        raise HTTPException(400, "There is nothing to retry.")
    failed = [t for t in runtime.run_tasks(last["id"]) if t["status"] in ("failed", "blocked")]
    pre = [{"type": t["type"], "params": {k: v for k, v in t["params"].items() if k != "feedback"}} for t in failed if t["type"] != "review_transcript"]
    if not pre:
        raise HTTPException(400, "There is nothing to retry.")
    return runtime.start_run(rid, "Retry the tasks that failed", {"preplanned": pre, "understanding": "Retry only the failed tasks – completed work is reused"})


@app.get("/api/recordings/{rid}/runs")
def list_runs(rid: str) -> list[dict]:
    rows = db.q("SELECT id, request, status, understanding, created_at, finished_at, replans FROM runs WHERE recording_id=? ORDER BY id DESC LIMIT 50", [rid])
    return rows


@app.get("/api/runs/active")
def active_runs() -> list[dict]:
    rows = db.q("SELECT r.id, r.recording_id, r.status, r.request, rec.title FROM runs r JOIN recordings rec ON rec.id=r.recording_id WHERE r.status IN ('planning','running','awaiting_input','awaiting_approval','cancelling') ORDER BY r.id DESC")
    for r in rows:
        d = runtime.run_detail(r["id"], 10 ** 12)
        r["progress"] = d["progress"]
        cur = [t["title"] for t in d["tasks"] if t["status"] == "running"]
        r["current"] = cur[0] if cur else None
    return rows


@app.get("/api/runs/{run_id}")
def run_detail(run_id: int, after: int = 0) -> dict:
    d = runtime.run_detail(run_id, after)
    if not d:
        raise HTTPException(404, "Run not found")
    return d


@app.post("/api/runs/{run_id}/amend")
def amend(run_id: int, body: dict = Body(...)) -> dict:
    if not runtime.get_run(run_id):
        raise HTTPException(404, "Run not found")
    runtime.amend(run_id, str(body.get("text", "")).strip(), kind="answer" if body.get("answer") else "amendment")
    return {"ok": True}


@app.post("/api/runs/{run_id}/approve")
def approve(run_id: int, body: dict = Body(...)) -> dict:
    try:
        runtime.approve(run_id, body["task_key"], body.get("decision", "approve"), body.get("edits"))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"ok": True}


@app.post("/api/runs/{run_id}/cancel")
def cancel(run_id: int) -> dict:
    runtime.cancel(run_id)
    return {"ok": True}


@app.get("/api/runs/{run_id}/download/{task_key}")
def run_download(run_id: int, task_key: str) -> FileResponse:
    t = next((x for x in runtime.run_tasks(run_id) if x["key"] == task_key), None)
    path = (t or {}).get("result", {}) and (t["result"] or {}).get("path")
    if not path or not Path(path).exists():
        raise HTTPException(404, "File not found")
    return FileResponse(path, filename=Path(path).name)


# ============================================================ question answering
def _adhoc_ctx(rid: str, agent: str, run_id: int = 0) -> Ctx:
    def lg(kind: str, message: str, **data: Any) -> None:
        if run_id:
            level = data.pop("level", "info")
            runtime.log_event(run_id, kind, message, agent=agent, level=level, **data)
    tb = ToolBox(log=lg, retries=2)
    return Ctx(run_id, {"type": "adhoc", "key": "adhoc", "params": {}}, rid, get_llm(), tb, lg)


@app.post("/api/ask")
def ask(body: dict = Body(...)) -> dict:
    ids = [i for i in (body.get("recording_ids") or ([body["recording_id"]] if body.get("recording_id") else [])) if i]
    q = str(body.get("question", "")).strip()
    if not ids or not q:
        raise HTTPException(400, "A question and at least one recording are required.")
    for i in ids:
        _rec_or_404(i)
    conv = body.get("conversation_id") or (f"rec:{ids[0]}" if len(ids) == 1 else f"multi:{uuid.uuid4().hex[:8]}")
    ans_lang = norm_lang(body.get("answer_language")) or None
    history = [{"role": m["role"], "content": m["content"]} for m in db.q("SELECT role, content FROM chat_messages WHERE conversation_id=? ORDER BY id DESC LIMIT 8", [conv])][::-1]
    run_id = db.x("INSERT INTO runs (recording_id, request, status, options, amendments, created_at) VALUES (?,?,?,?,?,?)", [ids[0], q, "running", db.jd({"kind": "qa"}), "[]", time.time()])
    runtime.log_event(run_id, "request", f"Question: {q}", agent="orchestrator")
    runtime.log_event(run_id, "delegate", "Orchestrator → Knowledge & QA Agent: answer with grounded retrieval", agent="retrieval")
    ctx = _adhoc_ctx(ids[0], "retrieval", run_id)
    now = time.time()
    db.x("INSERT INTO chat_messages (conversation_id, recording_id, role, content, created_at) VALUES (?,?,?,?,?)", [conv, ids[0], "user", q, now])
    try:
        res = AGENTS["retrieval"].ask(ctx, q, ids, ans_lang, history)
        runtime.set_run(run_id, status="completed", finished_at=time.time(), summary={"text": f"Answered with {len(res['citations'])} citation(s)"})
    except ProviderUnavailable as e:
        runtime.set_run(run_id, status="failed", finished_at=time.time())
        res = {"answer": f"⚠️ {e}", "found": False, "confidence": "low", "citations": [], "language": ans_lang, "notes": "", "grounding": {"ratio": 1, "unsupported": [], "uncited": []}, "trace": [], "ms": 0}
    except (LLMError, TransientError, TaskError) as e:
        runtime.set_run(run_id, status="failed", finished_at=time.time())
        res = {"answer": f"⚠️ I couldn't answer because of a temporary problem: {e}", "found": False, "confidence": "low", "citations": [], "language": ans_lang, "notes": "", "grounding": {"ratio": 1, "unsupported": [], "uncited": []}, "trace": [], "ms": 0}
    except Exception as e:  # noqa: BLE001
        log.exception("ask failed")
        runtime.set_run(run_id, status="failed", finished_at=time.time())
        res = {"answer": f"⚠️ Something went wrong while answering ({type(e).__name__}: {e}).", "found": False, "confidence": "low", "citations": [], "language": ans_lang, "notes": "", "grounding": {"ratio": 1, "unsupported": [], "uncited": []}, "trace": [], "ms": 0}
    meta = {k: res.get(k) for k in ("found", "confidence", "grounding", "trace", "language", "notes", "ms", "standalone_question")}
    mid = db.x("INSERT INTO chat_messages (conversation_id, recording_id, role, content, citations, meta, created_at) VALUES (?,?,?,?,?,?,?)",
               [conv, ids[0], "assistant", res["answer"], db.jd(res["citations"]), db.jd({**meta, "run_id": run_id, "recording_ids": ids}), time.time()])
    return {"id": mid, "conversation_id": conv, "run_id": run_id, **res}


@app.get("/api/chat/{conv}")
def chat_history(conv: str) -> list[dict]:
    rows = db.q("SELECT * FROM chat_messages WHERE conversation_id=? ORDER BY id", [conv])
    for r in rows:
        r["citations"] = db.jl(r["citations"], [])
        r["meta"] = db.jl(r["meta"], {})
    return rows


@app.delete("/api/chat/{conv}")
def clear_chat(conv: str) -> dict:
    db.x("DELETE FROM chat_messages WHERE conversation_id=?", [conv])
    return {"cleared": conv}


@app.post("/api/messages/{mid}/feedback")
def feedback(mid: int, body: dict = Body(...)) -> dict:
    v = 1 if int(body.get("value", 0)) > 0 else -1
    db.x("UPDATE chat_messages SET feedback=?, feedback_note=? WHERE id=?", [v, (body.get("note") or "")[:500], mid])
    return {"ok": True}


@app.get("/api/recordings/{rid}/suggestions")
def suggestions(rid: str) -> list[str]:
    _rec_or_404(rid)
    out = ["What were the main points discussed?", "What was the conclusion?"]
    tp = db.get_artifact(rid, "topics", None)
    if tp:
        for t in tp["data"]["topics"][:3]:
            out.append(f"Where was “{t['title']}” discussed, and what was said?")
    ins = db.get_artifact(rid, "insights", None)
    if ins and ins["data"].get("references"):
        if any(r["type"] in ("statistic", "figure") for r in ins["data"]["references"]):
            out.append("Did the speaker mention any statistics?")
    if ins and ins["data"].get("actions"):
        out.append("What action items or recommendations were given?")
    return out[:7]


@app.post("/api/search")
def search(body: dict = Body(...)) -> dict:
    q = str(body.get("query", "")).strip()
    if not q:
        return {"results": []}
    ctx = _adhoc_ctx("-", "retrieval")
    res = AGENTS["retrieval"].cross_search(q, body.get("recording_ids") or None)
    return {"results": res, "query": q}


# ============================================================ folders
@app.get("/api/folders")
def folders() -> list[dict]:
    return db.list_folders()


@app.post("/api/folders")
def new_folder(body: dict = Body(...)) -> dict:
    name = str(body.get("name", "")).strip()
    if not name:
        raise HTTPException(400, "Folder name required")
    return db.create_folder(name)


@app.patch("/api/folders/{fid}")
def rename_folder(fid: str, body: dict = Body(...)) -> dict:
    db.x("UPDATE folders SET name=? WHERE id=?", [str(body.get("name", "")).strip()[:80], fid])
    return {"ok": True}


@app.delete("/api/folders/{fid}")
def del_folder(fid: str) -> dict:
    db.x("UPDATE recordings SET folder_id=NULL WHERE folder_id=?", [fid])
    db.x("DELETE FROM folders WHERE id=?", [fid])
    return {"ok": True}


# ============================================================ reports
@app.get("/api/recordings/{rid}/report/sections")
def report_sections(rid: str) -> list[dict]:
    _rec_or_404(rid)
    return report_tool.available_sections(rid)


@app.post("/api/recordings/{rid}/report/preview")
def report_preview(rid: str, body: dict = Body(...)) -> dict:
    r = _rec_or_404(rid)
    lang = norm_lang(body.get("lang")) or r.get("language") or "en"
    labels = None
    warn = None
    if lang != "en":
        try:
            labels = AGENTS["translation"].translate_labels(_adhoc_ctx(rid, "translation"), lang)
        except Exception as e:  # noqa: BLE001
            warn = f"Headings stay in English: {str(e)[:120]}"
    blocks = report_tool.build_blocks(rid, body.get("sections") or ["overview", "detailed_summary", "topics", "takeaways", "qa", "actions"], lang, labels, norm_lang(body.get("translated_lang")) or lang)
    return {"blocks": blocks, "lang": lang, "warning": warn, "rtl": lang in RTL}


@app.post("/api/recordings/{rid}/report/export")
def report_export(rid: str, body: dict = Body(...)) -> Response:
    r = _rec_or_404(rid)
    fmt = str(body.get("format", "pdf")).lower()
    lang = norm_lang(body.get("lang")) or r.get("language") or "en"
    blocks = body.get("blocks")
    if not blocks:
        raise HTTPException(400, "Preview the report first, then approve it.")
    try:
        res = REGISTRY["report_generate"].fn(blocks=blocks, fmt=fmt, filename=f"{r['title']}_{lang}", lang=lang, out_dir=str(config.settings.data_dir / "exports" / rid))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Could not create the {fmt.upper()}: {e}") from e
    db.save_artifact(rid, "export", {"path": res["path"], "format": fmt, "lang": lang, "bytes": res["bytes"]}, lang, f"{fmt}-{int(time.time())}", {})
    mt = {"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "txt": "text/plain; charset=utf-8"}[fmt]
    return FileResponse(res["path"], media_type=mt, filename=Path(res["path"]).name)


# ============================================================ resilience testing (fault injection)
@app.get("/api/faults")
def faults() -> dict:
    return {"enabled": config.settings.debug_faults, "armed": FAULTS.snapshot(), "tools": sorted(REGISTRY)}


@app.post("/api/faults")
def arm_fault(body: dict = Body(...)) -> dict:
    if not config.settings.debug_faults:
        raise HTTPException(403, "Fault injection is disabled")
    tool = body.get("tool")
    if tool not in REGISTRY:
        raise HTTPException(400, "Unknown tool")
    FAULTS.arm(tool, int(body.get("times", 1)), body.get("mode", "transient"), "Simulated outage (resilience test)")
    return {"armed": FAULTS.snapshot()}


@app.delete("/api/faults")
def clear_faults() -> dict:
    FAULTS.clear()
    return {"armed": {}}


# ============================================================ bundled samples (one-click demo)
SAMPLE_INFO = {
    "lecture_intro_ml": ("Lecture", "4-min lecture · 5 topics · definitions, Q&A, action items, statistics"),
    "interview_remote_work": ("Interview", "75-s conversation between two voices (speaker separation)"),
    "clase_fotosintesis_es": ("Spanish lecture", "40-s non-English recording (language detection + translation)"),
    "song_echo": ("Song", "2-min synthetic song with sung lyrics (music path, structure, lyrics)"),
    "lecture_noisy_with_gap": ("Noisy lecture", "Background noise + an unintelligible section (uncertainty handling)"),
}


@app.get("/api/samples")
def samples() -> list[dict]:
    out = []
    for name, (kind, desc) in SAMPLE_INFO.items():
        f = SAMPLES / f"{name}.mp3"
        if f.exists():
            t = json.loads((SAMPLES / f"{name}.truth.json").read_text())
            out.append({"name": name, "kind": kind, "title": t["title"], "description": desc, "duration": t["duration"], "language": t["language"]})
    return out


@app.post("/api/samples/{name}/load")
def load_sample(name: str, body: dict = Body(default={})) -> dict:
    if name not in SAMPLE_INFO or not (SAMPLES / f"{name}.mp3").exists():
        raise HTTPException(404, "Unknown sample")
    t = json.loads((SAMPLES / f"{name}.truth.json").read_text())
    rid = service.ingest_file(str(SAMPLES / f"{name}.mp3"), f"{name}.mp3", t["title"], {})
    run = runtime.start_run(rid, build_request(body.get("instructions"), norm_lang(body.get("target_language"))), {"fresh": True, "checkpoint": bool(body.get("pause_for_review"))})
    return {"recording": _public_rec(db.get_recording(rid)), "run": run}


# ============================================================ frontend
@app.get("/{path:path}", include_in_schema=False)
def spa(path: str) -> Response:
    if path.startswith("api/"):
        raise HTTPException(404)
    if DIST.exists():
        f = (DIST / path).resolve()
        if path and DIST in f.parents and f.is_file():
            return FileResponse(f)
        return FileResponse(DIST / "index.html")
    return HTMLResponse("<h1>AudioMind API is running</h1><p>The frontend has not been built yet. Run <code>cd frontend && npm install && npm run build</code>, "
                        "or open the API docs at <a href='/docs'>/docs</a>.</p>")
