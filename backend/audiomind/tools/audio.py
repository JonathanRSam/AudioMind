"""Audio Processing Tool – thin, safe wrappers around FFmpeg/FFprobe plus decoding helpers."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

SUPPORTED_EXT = {".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".oga", ".opus", ".wma", ".aiff", ".aif", ".webm", ".mp4", ".mka", ".amr", ".3gp", ".caf"}


class AudioError(Exception):
    """User-facing audio problem (unsupported, corrupted, empty ...)."""


def ffmpeg_available() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _run(cmd: list[str], timeout: int = 3600, binary: bool = False) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout, text=not binary)
    except FileNotFoundError as e:
        raise AudioError("FFmpeg is not installed or not on PATH. Install it from https://ffmpeg.org/download.html") from e
    except subprocess.TimeoutExpired as e:
        raise AudioError("Audio processing timed out") from e


def probe(path: str) -> dict:
    r = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path], 60)
    if r.returncode != 0:
        raise AudioError("This file could not be read as audio (it may be corrupted, empty or not an audio format). " + (r.stderr or "").strip()[:200])
    j = json.loads(r.stdout or "{}")
    streams = [s for s in j.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise AudioError("No audio stream was found in this file.")
    a, fmt = streams[0], j.get("format", {})
    dur = float(fmt.get("duration") or a.get("duration") or 0)
    if dur <= 0:
        # some containers (raw aac, streams) lack a duration: measure by decoding
        dur = decoded_duration(path)
    return {
        "duration": dur, "format": (fmt.get("format_name") or "").split(",")[0], "codec": a.get("codec_name"),
        "sample_rate": int(a.get("sample_rate") or 0), "channels": int(a.get("channels") or 0),
        "bitrate": int(fmt.get("bit_rate") or a.get("bit_rate") or 0), "size_bytes": int(fmt.get("size") or Path(path).stat().st_size),
        "tags": fmt.get("tags") or {},
    }


def decoded_duration(path: str) -> float:
    r = _run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-f", "null", "-progress", "pipe:1", "-"], 3600)
    ms = re.findall(r"out_time_(?:us|ms)=(\d+)", r.stdout or "")
    return (int(ms[-1]) / 1e6) if ms else 0.0


def decode_check(path: str, header_duration: float) -> dict:
    r = _run(["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-vn", "-f", "null", "-progress", "pipe:1", "-"], 3600)
    ms = re.findall(r"out_time_(?:us|ms)=(\d+)", r.stdout or "")
    decoded = (int(ms[-1]) / 1e6) if ms else 0.0
    errs = [l for l in (r.stderr or "").splitlines() if l.strip()]
    truncated = header_duration > 5 and decoded < 0.93 * header_duration
    return {"decoded_duration": decoded, "errors": errs[:5], "n_errors": len(errs), "truncated": truncated, "ok": r.returncode == 0 and decoded > 0}


def silences(path: str, noise_db: int = -32, min_d: float = 0.5) -> list[tuple[float, float]]:
    r = _run(["ffmpeg", "-nostdin", "-i", path, "-vn", "-af", f"silencedetect=noise={noise_db}dB:d={min_d}", "-f", "null", "-"], 3600)
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr or "")]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr or "")]
    return list(zip(starts, ends[: len(starts)]))


def plan_chunks(duration: float, target: float, sil: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Cut as close to `target` seconds as possible, preferring the middle of a silence within ±25 % of the target."""
    if duration <= target * 1.15:
        return [(0.0, duration)]
    cuts, pos = [], 0.0
    mids = [(a + b) / 2 for a, b in sil]
    while duration - pos > target * 1.15:
        ideal = pos + target
        near = [m for m in mids if abs(m - ideal) <= target * 0.25 and m > pos + target * 0.5]
        cut = min(near, key=lambda m: abs(m - ideal)) if near else ideal
        cuts.append(cut)
        pos = cut
    pts = [0.0] + cuts + [duration]
    return list(zip(pts[:-1], pts[1:]))


def _has_encoder(name: str) -> bool:
    r = _run(["ffmpeg", "-hide_banner", "-encoders"], 30)
    return name in (r.stdout or "")


def extract_chunk(path: str, start: float, end: float, out: str) -> str:
    """Re-encode [start,end) as 16 kHz mono (small enough for any transcription API)."""
    codec = ["-c:a", "libmp3lame", "-b:a", "48k"] if out.endswith(".mp3") and _has_encoder("libmp3lame") else ["-c:a", "flac"]
    if codec[1] == "flac":
        out = re.sub(r"\.mp3$", ".flac", out)
    r = _run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", path, "-vn", "-ac", "1", "-ar", "16000", *codec, out], 1800)
    if r.returncode != 0 or not Path(out).exists():
        raise AudioError("Failed to extract an audio chunk: " + (r.stderr or "")[:200])
    return out


def split_audio(path: str, duration: float, target: float, out_dir: str, prefix: str = "chunk") -> list[dict]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    sil = silences(path) if duration > target * 1.15 else []
    plan = plan_chunks(duration, target, sil)
    chunks = []
    for i, (a, b) in enumerate(plan):
        f = extract_chunk(path, a, b, str(Path(out_dir) / f"{prefix}_{i:03d}.mp3"))
        chunks.append({"index": i, "start": round(a, 3), "end": round(b, 3), "path": f})
    return chunks


def decode_pcm(path: str, sr: int = 16000, start: float | None = None, dur: float | None = None) -> np.ndarray:
    """Decode to mono int16. Streams ffmpeg's output straight into one preallocated buffer (a naive capture holds ~3 copies, which matters for long files on small servers)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    try:
        total = float(probe(path).get("duration") or 0)
    except Exception:  # noqa: BLE001
        total = 0.0
    est = min(dur, max(0.0, total - (start or 0))) if dur is not None and total else (max(0.0, total - (start or 0)) if total else (dur or 600.0))
    buf = np.empty(int((est + 2) * sr), dtype=np.int16)
    n = 0
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as e:
        raise AudioError("FFmpeg is not installed or not on PATH. Install it from https://ffmpeg.org/download.html") from e
    assert proc.stdout is not None
    while True:
        block = proc.stdout.read(1 << 20)
        if not block:
            break
        k = len(block) // 2
        if n + k > len(buf):
            buf = np.concatenate([buf, np.empty(max(k, len(buf) // 2), dtype=np.int16)])
        buf[n:n + k] = np.frombuffer(block[: k * 2], dtype=np.int16)
        n += k
    err = proc.stderr.read().decode(errors="ignore") if proc.stderr else ""
    proc.wait()
    if proc.returncode != 0 and n == 0:
        raise AudioError("Could not decode audio: " + err[:200])
    return buf[:n].copy() if len(buf) > n * 1.3 else buf[:n]


def waveform_peaks(path: str, bins: int = 1200) -> list[float]:
    sr = 4000
    pcm = decode_pcm(path, sr)
    if len(pcm) == 0:
        return [0.0] * bins
    edges = np.linspace(0, len(pcm), bins + 1).astype(int)
    a = np.abs(pcm.astype(np.int32))
    peaks = np.array([a[edges[i]:max(edges[i] + 1, edges[i + 1])].max() for i in range(bins)], dtype=np.float32)
    peaks = peaks / (peaks.max() + 1e-9)
    return [round(float(p), 3) for p in peaks]
