"""Registers the remaining built-in tools: audio (FFmpeg/DSP), speech-to-text, metadata/database, calculator, numbers."""
from __future__ import annotations

import ast
import operator
import re
from pathlib import Path

from .. import db
from ..llm import get_llm
from ..llm.base import LLMError, ProviderUnavailable
from . import audio, dsp
from .registry import ToolError, register
from . import translate, vector, report  # noqa: F401  (registration side effects)


@register("audio_probe", "Inspect an audio file with FFprobe: duration, codec, sample rate, channels, bitrate.", "audio")
def audio_probe(path: str) -> dict:
    try:
        return audio.probe(path)
    except audio.AudioError as e:
        raise ToolError(str(e)) from e


@register("audio_check", "Decode the whole file with FFmpeg to detect corruption / truncation.", "audio")
def audio_check(path: str, header_duration: float) -> dict:
    try:
        return audio.decode_check(path, header_duration)
    except audio.AudioError as e:
        raise ToolError(str(e)) from e


@register("audio_profile", "Estimate speech-vs-music character, loudness, SNR and clipping from sampled windows of the audio.", "audio")
def audio_profile(path: str) -> dict:
    try:
        return dsp.profile_audio(audio.decode_pcm(path, 16000))
    except audio.AudioError as e:
        raise ToolError(str(e)) from e


@register("audio_split", "Split a long recording into silence-aligned chunks (16 kHz mono) and return their original offsets.", "audio")
def audio_split(path: str, duration: float, target: float, out_dir: str, prefix: str = "chunk") -> list[dict]:
    try:
        return audio.split_audio(path, duration, target, out_dir, prefix)
    except audio.AudioError as e:
        raise ToolError(str(e)) from e


@register("audio_extract", "Extract a time range of a file as a small 16 kHz mono chunk.", "audio")
def audio_extract(path: str, start: float, end: float, out: str) -> dict:
    try:
        return {"path": audio.extract_chunk(path, start, end, out)}
    except audio.AudioError as e:
        raise ToolError(str(e)) from e


@register("speech_to_text", "Transcribe an audio chunk with a speech-recognition model; returns timestamped segments and the detected language.", "speech")
def speech_to_text(path: str, language: str | None = None, prompt: str | None = None, hint: dict | None = None) -> dict:
    try:
        return get_llm().transcribe(path, language=language, prompt=prompt, hint=hint)
    except ProviderUnavailable as e:
        raise ToolError(str(e), transient=False) from e
    except LLMError as e:
        raise ToolError(str(e), transient=False) from e


@register("speaker_cluster", "Separate speakers by acoustic clustering of the transcript segments (experimental).", "audio")
def speaker_cluster(path: str, segments: list[dict]) -> dict:
    try:
        return dsp.cluster_speakers(audio.decode_pcm(path, 16000), segments)
    except audio.AudioError as e:
        raise ToolError(str(e)) from e


@register("music_features", "Compute tempo, key, energy, timbre cues and a self-similarity based song structure for a music recording.", "audio")
def music_features(path: str, lyric_spans: list | None = None) -> dict:
    try:
        return dsp.analyse_music(audio.decode_pcm(path, 22050), 22050, [tuple(x) for x in lyric_spans] if lyric_spans else None)
    except audio.AudioError as e:
        raise ToolError(str(e)) from e


# ----- metadata / database tool -----------------------------------------------------------
@register("db_save_segments", "Persist transcript segments for a recording.", "storage")
def db_save_segments(recording_id: str, segments: list[dict]) -> dict:
    db.replace_segments(recording_id, segments)
    return {"saved": len(segments)}


@register("db_save_artifact", "Persist an analysis artifact (summary, topics, insights, translation ...).", "storage")
def db_save_artifact(recording_id: str, kind: str, data: dict, lang: str = "", variant: str = "", meta: dict | None = None) -> dict:
    db.save_artifact(recording_id, kind, data, lang, variant, meta)
    return {"kind": kind, "variant": variant, "lang": lang}


@register("db_get_artifact", "Read a stored analysis artifact.", "storage")
def db_get_artifact(recording_id: str, kind: str, lang: str | None = None, variant: str = "") -> dict | None:
    a = db.get_artifact(recording_id, kind, lang, variant)
    return a["data"] if a else None


@register("db_update_recording", "Update recording metadata / processing status.", "storage")
def db_update_recording(recording_id: str, fields: dict) -> dict:
    db.update_recording(recording_id, **fields)
    return {"updated": list(fields)}


# ----- text utilities for analysis agents -------------------------------------------------
_NUM = re.compile(r"(?<![\w.])(\$?\d[\d,]*(?:\.\d+)?\s?(?:%|percent|million|billion|thousand|k)?)", re.I)
_WORDNUM = re.compile(r"\b((?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|percent))*(?:\s+percent)?)\b", re.I)


@register("find_numbers", "Find numbers, percentages and figures in the transcript text (statistics extraction).", "analysis")
def find_numbers(segments: list[dict]) -> list[dict]:
    out = []
    for s in segments:
        for m in list(_NUM.finditer(s["text"])) + list(_WORDNUM.finditer(s["text"])):
            tok = m.group(1).strip()
            if tok and tok.lower() not in ("one", "k"):
                out.append({"seg": s["idx"], "start": s["start"], "value": tok, "text": s["text"]})
    return out


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod}


def _ev(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        return _OPS[type(n.op)](_ev(n.left), _ev(n.right))
    if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
        return _OPS[type(n.op)](_ev(n.operand))
    raise ToolError("unsupported expression")


@register("calculator", "Evaluate a basic arithmetic expression (used to verify figures mentioned in recordings).", "analysis")
def calculator(expression: str) -> dict:
    try:
        return {"expression": expression, "result": _ev(ast.parse(expression, mode="eval").body)}
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"cannot evaluate: {e}") from e
