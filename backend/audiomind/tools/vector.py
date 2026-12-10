"""Vector Search & Retrieval Tool: ChromaDB (dense) + SQLite FTS5 (lexical), fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import logging
import re
import threading

from .. import config, db
from ..utils import content_words
from .embeddings import get_embedder
from .registry import ToolError, register

log = logging.getLogger("audiomind.vector")
_lock = threading.Lock()
_client = None


def _col():
    global _client
    import chromadb
    from chromadb.config import Settings as CS
    with _lock:
        if _client is None:
            _client = chromadb.PersistentClient(path=str(config.settings.data_dir / "chroma"), settings=CS(anonymized_telemetry=False))
        emb = get_embedder()
        return _client.get_or_create_collection(f"segments_{emb.id}", metadata={"hnsw:space": "cosine"})


def _flat(meta: dict) -> dict:
    return {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in meta.items() if v is not None}


@register("vector_index", "Embed text chunks of a recording and store them in the vector database (ChromaDB).", "retrieval")
def vector_index(recording_id: str, chunks: list[dict]) -> dict:
    """chunks: [{id, text, meta:{kind,start,end,seg_start,seg_end,speaker,topic,lang}}]"""
    emb = get_embedder()
    try:
        col = _col()
        col.delete(where={"recording_id": recording_id})
        B = 64
        for i in range(0, len(chunks), B):
            part = chunks[i:i + B]
            vecs = emb.embed([c["text"] for c in part], "passage")
            col.add(ids=[f"{recording_id}:{c['id']}" for c in part], embeddings=vecs.tolist(), documents=[c["text"] for c in part],
                    metadatas=[_flat({**c["meta"], "recording_id": recording_id, "cid": c["id"]}) for c in part])
        return {"indexed": len(chunks), "backend": emb.id, "store": "chromadb"}
    except Exception as e:  # noqa: BLE001
        log.warning("vector store failure: %s", e)
        raise ToolError(f"vector database error: {e}", transient=False) from e


@register("vector_delete", "Remove all vectors of a recording.", "retrieval")
def vector_delete(recording_id: str) -> dict:
    try:
        _col().delete(where={"recording_id": recording_id})
    except Exception as e:  # noqa: BLE001
        log.warning("vector delete failed: %s", e)
    return {"deleted": recording_id}


def _fts_query(query: str) -> str | None:
    words = list(dict.fromkeys(content_words(query)))[:12]
    return " OR ".join(f'"{w}"' for w in words) if words else None


def lexical(query: str, recording_ids: list[str] | None, k: int, kinds: tuple[str, ...] = ("segment",)) -> list[dict]:
    fq = _fts_query(query)
    if not fq:
        return []
    sql = "SELECT recording_id, kind, ref, start, text, bm25(search_fts) AS r FROM search_fts WHERE search_fts MATCH ?"
    args: list = [fq]
    if recording_ids:
        sql += f" AND recording_id IN ({','.join('?' * len(recording_ids))})"
        args += recording_ids
    if kinds:
        sql += f" AND kind IN ({','.join('?' * len(kinds))})"
        args += list(kinds)
    sql += " ORDER BY r LIMIT ?"
    args.append(k)
    try:
        rows = db.q(sql, args)
    except Exception:  # malformed MATCH expression etc.
        return []
    return [{"recording_id": r["recording_id"], "kind": r["kind"], "ref": r["ref"], "start": r["start"], "text": r["text"], "score": -r["r"]} for r in rows]


@register("vector_search", "Semantic + keyword search over indexed transcript chunks and analysis items. Returns ranked passages with timestamps.", "retrieval")
def vector_search(query: str, recording_ids: list[str] | None = None, k: int = 8, kinds: list[str] | None = None) -> dict:
    dense: list[dict] = []
    degraded = None
    try:
        col = _col()
        where = None
        conds = []
        if recording_ids:
            conds.append({"recording_id": recording_ids[0]} if len(recording_ids) == 1 else {"recording_id": {"$in": recording_ids}})
        if kinds:
            conds.append({"kind": kinds[0]} if len(kinds) == 1 else {"kind": {"$in": kinds}})
        where = conds[0] if len(conds) == 1 else ({"$and": conds} if conds else None)
        vec = get_embedder().embed([query], "query")[0].tolist()
        res = col.query(query_embeddings=[vec], n_results=max(k * 2, 10), where=where)
        for i, cid in enumerate(res["ids"][0]):
            m = res["metadatas"][0][i]
            dense.append({"key": cid, "text": res["documents"][0][i], "meta": m, "dense": 1 - res["distances"][0][i]})
    except Exception as e:  # noqa: BLE001 - degrade to lexical retrieval
        degraded = f"vector store unavailable ({str(e)[:80]}); using keyword search only"
    lex = lexical(query, recording_ids, k * 2, ("segment",))
    # fuse (RRF) – lexical hits are single segments, dense hits are chunks; fuse on (recording, seg idx) overlap
    fused: dict[str, dict] = {}
    for rank, h in enumerate(dense):
        fused[h["key"]] = {"key": h["key"], "text": h["text"], "meta": h["meta"], "score": 1 / (60 + rank), "dense": round(h["dense"], 3)}
    for rank, h in enumerate(lex):
        try:
            idx = int(h["ref"])
        except Exception:
            continue
        hit = next((f for f in fused.values() if f["meta"].get("recording_id") == h["recording_id"] and f["meta"].get("kind") == "transcript"
                    and int(f["meta"].get("seg_start", -1)) <= idx <= int(f["meta"].get("seg_end", -2))), None)
        if hit:
            hit["score"] += 1 / (60 + rank)
            hit["lexical"] = True
        else:
            key = f"{h['recording_id']}:lex{idx}"
            fused[key] = {"key": key, "text": h["text"], "score": 1 / (60 + rank), "lexical": True,
                          "meta": {"recording_id": h["recording_id"], "kind": "transcript", "seg_start": idx, "seg_end": idx, "start": h["start"], "end": h["start"]}}
    hits = sorted(fused.values(), key=lambda f: -f["score"])[:k]
    return {"hits": hits, "degraded": degraded, "backend": get_embedder().id}


def strip_markup(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()
