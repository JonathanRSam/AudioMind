"""SQLite persistence: recordings, segments, artifacts, runs/tasks/events, chat, corrections, settings + FTS search."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterable

from . import config

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS folders (id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at REAL);
CREATE TABLE IF NOT EXISTS recordings (
  id TEXT PRIMARY KEY, title TEXT, filename TEXT, stored_path TEXT, format TEXT, size_bytes INTEGER,
  duration REAL, sample_rate INTEGER, channels INTEGER, bitrate INTEGER, language TEXT, language_confidence REAL,
  audio_type TEXT DEFAULT 'unknown', audio_profile TEXT, status TEXT DEFAULT 'uploaded', status_detail TEXT,
  description TEXT DEFAULT '', tags TEXT DEFAULT '[]', folder_id TEXT, options TEXT DEFAULT '{}',
  speakers TEXT DEFAULT '{}', stale INTEGER DEFAULT 0, created_at REAL, updated_at REAL);
CREATE TABLE IF NOT EXISTS segments (
  id INTEGER PRIMARY KEY AUTOINCREMENT, recording_id TEXT NOT NULL, idx INTEGER NOT NULL, start REAL, end REAL,
  text TEXT, original_text TEXT, speaker TEXT, confidence REAL, uncertain INTEGER DEFAULT 0, corrected INTEGER DEFAULT 0,
  kind TEXT DEFAULT 'speech', chunk INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS ix_seg_rec ON segments(recording_id, idx);
CREATE TABLE IF NOT EXISTS translations (
  recording_id TEXT, lang TEXT, segment_id INTEGER, text TEXT, note TEXT, PRIMARY KEY(recording_id, lang, segment_id));
CREATE TABLE IF NOT EXISTS artifacts (
  id INTEGER PRIMARY KEY AUTOINCREMENT, recording_id TEXT NOT NULL, kind TEXT NOT NULL, variant TEXT DEFAULT '', lang TEXT DEFAULT '',
  data TEXT, meta TEXT DEFAULT '{}', stale INTEGER DEFAULT 0, created_at REAL, updated_at REAL,
  UNIQUE(recording_id, kind, variant, lang));
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, recording_id TEXT, request TEXT, status TEXT, understanding TEXT, question TEXT,
  options TEXT DEFAULT '{}', amendments TEXT DEFAULT '[]', summary TEXT, replans INTEGER DEFAULT 0, created_at REAL, finished_at REAL);
CREATE TABLE IF NOT EXISTS run_tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, key TEXT, type TEXT, agent TEXT, title TEXT, params TEXT DEFAULT '{}',
  deps TEXT DEFAULT '[]', status TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0, result TEXT, error TEXT, tools TEXT DEFAULT '[]',
  requires_approval INTEGER DEFAULT 0, approval TEXT, reason TEXT, origin TEXT DEFAULT 'plan', started_at REAL, finished_at REAL, progress REAL DEFAULT 0);
CREATE INDEX IF NOT EXISTS ix_task_run ON run_tasks(run_id);
CREATE TABLE IF NOT EXISTS run_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, recording_id TEXT, ts REAL, level TEXT, agent TEXT, kind TEXT, task_key TEXT, message TEXT, data TEXT);
CREATE INDEX IF NOT EXISTS ix_ev_run ON run_events(run_id, id);
CREATE TABLE IF NOT EXISTS chat_messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT, recording_id TEXT, role TEXT, content TEXT, citations TEXT DEFAULT '[]',
  meta TEXT DEFAULT '{}', feedback INTEGER DEFAULT 0, feedback_note TEXT, created_at REAL);
CREATE INDEX IF NOT EXISTS ix_chat_conv ON chat_messages(conversation_id, id);
CREATE TABLE IF NOT EXISTS corrections (
  id INTEGER PRIMARY KEY AUTOINCREMENT, recording_id TEXT, segment_id INTEGER, old_text TEXT, new_text TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS search_fts USING fts5(
  recording_id UNINDEXED, kind UNINDEXED, ref UNINDEXED, start UNINDEXED, text, tokenize='unicode61 remove_diacritics 2');
"""

_init_lock = threading.Lock()
_initialised: set[str] = set()


def _connect() -> sqlite3.Connection:
    path = str(config.settings.db_path)
    c = sqlite3.connect(path, timeout=30, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA busy_timeout=30000")
    c.execute("PRAGMA foreign_keys=OFF")
    if path not in _initialised:
        with _init_lock:
            c.executescript(SCHEMA)
            _initialised.add(path)
    return c


@contextmanager
def conn():
    c = _connect()
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()


def q(sql: str, args: Iterable = ()) -> list[dict]:
    with conn() as c:
        return [dict(r) for r in c.execute(sql, tuple(args)).fetchall()]


def q1(sql: str, args: Iterable = ()) -> dict | None:
    r = q(sql, args)
    return r[0] if r else None


def x(sql: str, args: Iterable = ()) -> int:
    with conn() as c:
        return c.execute(sql, tuple(args)).lastrowid


def xmany(sql: str, rows: Iterable[Iterable]) -> None:
    with conn() as c:
        c.executemany(sql, [tuple(r) for r in rows])


def now() -> float:
    return time.time()


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def jd(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, default=str)


def jl(v: str | None, default: Any = None) -> Any:
    if v is None or v == "":
        return default
    try:
        return json.loads(v)
    except Exception:
        return default


# ------------------------------------------------------------------ recordings
REC_JSON = {"tags": [], "options": {}, "speakers": {}, "audio_profile": None}


def _rec(r: dict | None) -> dict | None:
    if not r:
        return None
    for k, d in REC_JSON.items():
        r[k] = jl(r.get(k), d)
    r["stale"] = bool(r.get("stale"))
    return r


def create_recording(**f) -> str:
    rid = f.pop("id", None) or new_id()
    f.setdefault("created_at", now())
    f["updated_at"] = now()
    for k in ("tags", "options", "speakers", "audio_profile"):
        if k in f and not isinstance(f[k], str):
            f[k] = jd(f[k])
    cols = ["id"] + list(f)
    x(f"INSERT INTO recordings ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", [rid] + list(f.values()))
    return rid


def update_recording(rid: str, **f) -> None:
    if not f:
        return
    for k in ("tags", "options", "speakers", "audio_profile"):
        if k in f and not isinstance(f[k], str):
            f[k] = jd(f[k])
    f["updated_at"] = now()
    x(f"UPDATE recordings SET {','.join(k + '=?' for k in f)} WHERE id=?", list(f.values()) + [rid])


def get_recording(rid: str) -> dict | None:
    return _rec(q1("SELECT * FROM recordings WHERE id=?", [rid]))


def list_recordings(search: str = "", folder_id: str | None = None, status: str | None = None, language: str | None = None,
                    min_dur: float | None = None, max_dur: float | None = None, since: float | None = None, until: float | None = None,
                    tag: str | None = None, audio_type: str | None = None) -> list[dict]:
    sql, args = "SELECT * FROM recordings WHERE 1=1", []
    if search:
        like = f"%{search}%"
        sql += " AND (title LIKE ? OR filename LIKE ? OR description LIKE ? OR tags LIKE ?)"
        args += [like] * 4
    if folder_id == "none":
        sql += " AND (folder_id IS NULL OR folder_id='')"
    elif folder_id:
        sql += " AND folder_id=?"
        args.append(folder_id)
    for col, val, op in (("status", status, "="), ("language", language, "="), ("audio_type", audio_type, "="),
                         ("duration", min_dur, ">="), ("duration", max_dur, "<="), ("created_at", since, ">="), ("created_at", until, "<=")):
        if val not in (None, ""):
            sql += f" AND {col} {op} ?"
            args.append(val)
    if tag:
        sql += " AND tags LIKE ?"
        args.append(f'%"{tag}"%')
    sql += " ORDER BY created_at DESC"
    return [_rec(r) for r in q(sql, args)]


def delete_recording_rows(rid: str) -> None:
    with conn() as c:
        for t in ("segments", "translations", "artifacts", "chat_messages", "corrections", "search_fts"):
            c.execute(f"DELETE FROM {t} WHERE recording_id=?", (rid,))
        c.execute("DELETE FROM run_events WHERE recording_id=?", (rid,))
        c.execute("DELETE FROM run_tasks WHERE run_id IN (SELECT id FROM runs WHERE recording_id=?)", (rid,))
        c.execute("DELETE FROM runs WHERE recording_id=?", (rid,))
        c.execute("DELETE FROM recordings WHERE id=?", (rid,))


# ------------------------------------------------------------------ segments
def replace_segments(rid: str, segs: list[dict]) -> None:
    with conn() as c:
        c.execute("DELETE FROM segments WHERE recording_id=?", (rid,))
        c.execute("DELETE FROM translations WHERE recording_id=?", (rid,))
        c.executemany(
            "INSERT INTO segments (recording_id, idx, start, end, text, original_text, speaker, confidence, uncertain, kind, chunk) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(rid, i, s["start"], s["end"], s["text"], s["text"], s.get("speaker"), s.get("confidence"), int(bool(s.get("uncertain"))),
              s.get("kind", "speech"), s.get("chunk", 0)) for i, s in enumerate(segs)])
    reindex_segments_fts(rid)


def get_segments(rid: str) -> list[dict]:
    rows = q("SELECT * FROM segments WHERE recording_id=? ORDER BY idx", [rid])
    for r in rows:
        r["uncertain"] = bool(r["uncertain"])
        r["corrected"] = bool(r["corrected"])
    return rows


def update_segment_speakers(rid: str, mapping: dict[int, str]) -> None:
    with conn() as c:
        c.executemany("UPDATE segments SET speaker=? WHERE recording_id=? AND idx=?", [(sp, rid, i) for i, sp in mapping.items()])


def reindex_segments_fts(rid: str) -> None:
    with conn() as c:
        c.execute("DELETE FROM search_fts WHERE recording_id=? AND kind='segment'", (rid,))
        c.execute("INSERT INTO search_fts (recording_id, kind, ref, start, text) SELECT recording_id,'segment',idx,start,text FROM segments WHERE recording_id=?", (rid,))


def fts_replace(rid: str, kind: str, rows: list[tuple[str, float | None, str]]) -> None:
    """rows: (ref, start, text)"""
    with conn() as c:
        c.execute("DELETE FROM search_fts WHERE recording_id=? AND kind=?", (rid, kind))
        c.executemany("INSERT INTO search_fts (recording_id, kind, ref, start, text) VALUES (?,?,?,?,?)", [(rid, kind, r, s, t) for r, s, t in rows if t])


# ------------------------------------------------------------------ translations / artifacts
def save_translations(rid: str, lang: str, rows: list[tuple[int, str, str | None]]) -> None:
    with conn() as c:
        c.executemany("INSERT OR REPLACE INTO translations (recording_id, lang, segment_id, text, note) VALUES (?,?,?,?,?)",
                      [(rid, lang, sid, t, n) for sid, t, n in rows])


def get_translations(rid: str, lang: str) -> dict[int, dict]:
    return {r["segment_id"]: {"text": r["text"], "note": r["note"]} for r in q("SELECT * FROM translations WHERE recording_id=? AND lang=?", [rid, lang])}


def translation_langs(rid: str) -> list[str]:
    return [r["lang"] for r in q("SELECT DISTINCT lang FROM translations WHERE recording_id=?", [rid])]


def save_artifact(rid: str, kind: str, data: Any, lang: str = "", variant: str = "", meta: dict | None = None) -> None:
    t = now()
    with conn() as c:
        c.execute(
            "INSERT INTO artifacts (recording_id, kind, variant, lang, data, meta, stale, created_at, updated_at) VALUES (?,?,?,?,?,?,0,?,?) "
            "ON CONFLICT(recording_id, kind, variant, lang) DO UPDATE SET data=excluded.data, meta=excluded.meta, stale=0, updated_at=excluded.updated_at",
            (rid, kind, variant, lang, jd(data), jd(meta or {}), t, t))


def _art(r: dict | None) -> dict | None:
    if not r:
        return None
    r["data"] = jl(r["data"])
    r["meta"] = jl(r["meta"], {})
    r["stale"] = bool(r["stale"])
    return r


def get_artifact(rid: str, kind: str, lang: str | None = None, variant: str = "") -> dict | None:
    if lang is None:
        return _art(q1("SELECT * FROM artifacts WHERE recording_id=? AND kind=? AND variant=? ORDER BY (lang=?) DESC, updated_at DESC",
                       [rid, kind, variant, (get_recording(rid) or {}).get("language") or ""]))
    return _art(q1("SELECT * FROM artifacts WHERE recording_id=? AND kind=? AND variant=? AND lang=?", [rid, kind, variant, lang]))


def list_artifacts(rid: str, kind: str | None = None, with_data: bool = True) -> list[dict]:
    rows = q("SELECT * FROM artifacts WHERE recording_id=?" + (" AND kind=?" if kind else "") + " ORDER BY id", [rid] + ([kind] if kind else []))
    out = []
    for r in rows:
        r = _art(r)
        if not with_data:
            r.pop("data")
        out.append(r)
    return out


def mark_stale(rid: str, kinds: Iterable[str] | None = None) -> None:
    if kinds:
        ks = list(kinds)
        x(f"UPDATE artifacts SET stale=1 WHERE recording_id=? AND kind IN ({','.join('?' * len(ks))})", [rid] + ks)
    else:
        x("UPDATE artifacts SET stale=1 WHERE recording_id=?", [rid])
    x("UPDATE recordings SET stale=1 WHERE id=?", [rid])


def delete_artifacts(rid: str, kinds: Iterable[str] | None = None) -> None:
    if kinds:
        ks = list(kinds)
        x(f"DELETE FROM artifacts WHERE recording_id=? AND kind IN ({','.join('?' * len(ks))})", [rid] + ks)
    else:
        x("DELETE FROM artifacts WHERE recording_id=?", [rid])


# ------------------------------------------------------------------ settings
def get_setting(key: str, default: Any = None) -> Any:
    r = q1("SELECT value FROM settings WHERE key=?", [key])
    return jl(r["value"], default) if r else default


def set_setting(key: str, value: Any) -> None:
    x("INSERT INTO settings (key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", [key, jd(value)])


# ------------------------------------------------------------------ folders
def list_folders() -> list[dict]:
    rows = q("SELECT f.*, (SELECT COUNT(*) FROM recordings r WHERE r.folder_id=f.id) AS count FROM folders f ORDER BY name")
    return rows


def create_folder(name: str) -> dict:
    fid = new_id()
    x("INSERT INTO folders (id, name, created_at) VALUES (?,?,?)", [fid, name.strip()[:80], now()])
    return {"id": fid, "name": name.strip()[:80]}
