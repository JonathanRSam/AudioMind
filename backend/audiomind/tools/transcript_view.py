"""Shared helper: group segments into readable paragraphs (speaker turns, pauses, topic starts)."""
from __future__ import annotations


def paragraphs(segs: list[dict], topic_starts: set[int] | None = None, max_segs: int = 6, gap: float = 1.6) -> list[dict]:
    out: list[dict] = []
    cur: list[dict] = []
    for i, s in enumerate(segs):
        if cur:
            prev = cur[-1]
            new = (s.get("speaker") != prev.get("speaker") or s["start"] - prev["end"] > gap or len(cur) >= max_segs
                   or (topic_starts and s["idx"] in topic_starts))
            if new:
                out.append(_mk(cur))
                cur = []
        cur.append(s)
    if cur:
        out.append(_mk(cur))
    return out


def _mk(cur: list[dict]) -> dict:
    return {"start": cur[0]["start"], "end": cur[-1]["end"], "speaker": cur[0].get("speaker"), "segments": cur, "first_idx": cur[0]["idx"], "last_idx": cur[-1]["idx"]}
