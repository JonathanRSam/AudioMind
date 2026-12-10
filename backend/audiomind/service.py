"""Application services shared by the API and scripts: ingest, delete, corrections, export."""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

from . import config, db
from .tools import audio
from .tools.registry import REGISTRY


class IngestError(Exception):
    pass


def safe_name(name: str) -> str:
    base = Path(name or "recording").name
    return re.sub(r"[^\w\-. ()\[\]]+", "_", base)[:120] or "recording"


def ingest_file(src_path: str, filename: str, title: str | None = None, options: dict | None = None, folder_id: str | None = None, move: bool = False) -> str:
    s = config.settings
    if not audio.ffmpeg_available():
        raise IngestError("FFmpeg is not installed or not on PATH. Install FFmpeg (https://ffmpeg.org/download.html) and restart AudioMind.")
    size = Path(src_path).stat().st_size
    if size == 0:
        raise IngestError("The uploaded file is empty.")
    if size > s.max_upload_mb * 1024 * 1024:
        raise IngestError(f"The file is {size / 1e6:.0f} MB; the limit is {s.max_upload_mb} MB.")
    ext = Path(filename).suffix.lower()
    try:
        meta = audio.probe(src_path)
    except audio.AudioError as e:
        raise IngestError(f"“{filename}” is not a readable audio file. {e}") from e
    if ext and ext not in audio.SUPPORTED_EXT:
        # content is valid audio even though the extension is unusual – accept but note it
        pass
    if meta["duration"] > s.max_duration_s:
        raise IngestError(f"This recording is {meta['duration'] / 3600:.1f} h long; the limit is {s.max_duration_s / 3600:.0f} h.")
    rid = db.new_id()
    dest = s.data_dir / "uploads" / rid / safe_name(filename)
    dest.parent.mkdir(parents=True, exist_ok=True)
    (shutil.move if move else shutil.copyfile)(src_path, dest)
    db.create_recording(id=rid, title=(title or Path(filename).stem)[:200], filename=safe_name(filename), stored_path=str(dest), format=meta["format"], size_bytes=meta["size_bytes"],
                        duration=meta["duration"], sample_rate=meta["sample_rate"], channels=meta["channels"], bitrate=meta["bitrate"], status="uploaded", status_detail="Uploaded",
                        options=options or {}, folder_id=folder_id or None, tags=[], speakers={})
    return rid


def delete_recording(rid: str) -> None:
    from .orchestrator import runtime
    rec = db.get_recording(rid)
    if not rec:
        return
    active = db.q1("SELECT id FROM runs WHERE recording_id=? AND status IN ('planning','running','awaiting_input','awaiting_approval')", [rid])
    if active:
        runtime.cancel(active["id"])
        for _ in range(40):
            time.sleep(0.25)
            r = runtime.get_run(active["id"])
            if r and r["status"] not in runtime.ACTIVE + ("cancelling",):
                break
    REGISTRY["vector_delete"].fn(recording_id=rid)
    db.delete_recording_rows(rid)
    for sub in ("uploads", "chunks", "exports"):
        shutil.rmtree(config.settings.data_dir / sub / rid, ignore_errors=True)
    (config.settings.data_dir / "peaks" / f"{rid}.json").unlink(missing_ok=True)


def correct_segment(rid: str, idx: int, new_text: str) -> dict:
    """Human-in-the-loop transcript correction. Persists the correction, refreshes search, invalidates dependent outputs for that segment."""
    seg = db.q1("SELECT * FROM segments WHERE recording_id=? AND idx=?", [rid, idx])
    if not seg:
        raise KeyError("segment not found")
    new_text = new_text.strip()
    if not new_text or new_text == seg["text"]:
        return {"changed": False}
    db.x("UPDATE segments SET text=?, corrected=1, uncertain=0 WHERE id=?", [new_text, seg["id"]])
    db.x("INSERT INTO corrections (recording_id, segment_id, old_text, new_text, created_at) VALUES (?,?,?,?,?)", [rid, seg["id"], seg["text"], new_text, time.time()])
    db.x("DELETE FROM translations WHERE recording_id=? AND segment_id=?", [rid, seg["id"]])  # re-translated incrementally on demand
    db.reindex_segments_fts(rid)
    db.mark_stale(rid, ["topics", "insights", "summary", "custom", "music"])
    return {"changed": True, "stale": True}


def reanalysis_tasks(rid: str) -> list[dict]:
    """Task list that re-runs everything that was produced before (after corrections)."""
    out: list[dict] = []
    rec = db.get_recording(rid)
    for a in db.list_artifacts(rid):
        k = a["kind"]
        if a["meta"].get("translated_from"):
            continue
        if k == "topics": out.append({"type": "topics", "params": {"force": True}})
        elif k == "insights": out.append({"type": "insights", "params": {"force": True}})
        elif k == "summary":
            v, _, h = a["variant"].partition("~")
            if not h:
                out.append({"type": "summary", "params": {"variant": v, "force": True, **({"lang": a["lang"]} if a["lang"] != (rec.get("language") or "") else {})}})
    for lang in db.translation_langs(rid):
        out.append({"type": "translate_transcript", "params": {"lang": lang}})
        for a in db.list_artifacts(rid):
            if a["lang"] == lang and a["meta"].get("translated_from") and a["kind"] in ("topics", "insights", "summary"):
                out.append({"type": "translate_artifact", "params": {"kind": a["kind"], "variant": a["variant"], "lang": lang, "force": True}})
    out.append({"type": "index", "params": {}})
    out.append({"type": "qa_check", "params": {}})
    return out
