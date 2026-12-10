"""Pure-numpy signal processing: speech/music profiling, light-weight speaker clustering, music analysis.
These are deliberately simple, dependency-free heuristics; every consumer reports them as *estimates*."""
from __future__ import annotations

import numpy as np

SR_SPEECH = 16000


# ------------------------------------------------------------------ primitives
def _frames(x: np.ndarray, n: int, hop: int) -> np.ndarray:
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    return np.lib.stride_tricks.sliding_window_view(x, n)[::hop]


def stft_mag(x: np.ndarray, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    w = np.hanning(n_fft).astype(np.float32)
    f = _frames(x.astype(np.float32), n_fft, hop) * w
    return np.abs(np.fft.rfft(f, axis=1)).astype(np.float32)


def mel_fb(sr: int, n_fft: int, n_mels: int = 24, fmin: float = 40, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sr / 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    pts = inv(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    bins = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        a, b, c = bins[i], bins[i + 1], bins[i + 2]
        if b > a:
            fb[i, a:b] = (np.arange(a, b) - a) / (b - a)
        if c > b:
            fb[i, b:c] = (c - np.arange(b, c)) / (c - b)
    return fb


def log_mel(x: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256, n_mels: int = 24) -> np.ndarray:
    S = stft_mag(x, n_fft, hop) ** 2
    return np.log(S @ mel_fb(sr, n_fft, n_mels).T + 1e-8)


def mfcc(x: np.ndarray, sr: int, n: int = 13) -> np.ndarray:
    lm = log_mel(x, sr, 512, 160, 26)
    k = np.arange(26)
    dct = np.cos(np.pi / 26 * (k + 0.5)[None, :] * np.arange(n)[:, None])
    return lm @ dct.T


def f0_median(x: np.ndarray, sr: int) -> float | None:
    fr = _frames(x.astype(np.float32), int(0.04 * sr), int(0.02 * sr))
    lo, hi = int(sr / 400), int(sr / 60)
    vals = []
    for f in fr[:: max(1, len(fr) // 120)]:
        f = f - f.mean()
        e = float(f @ f)
        if e < 1e-4 * len(f):
            continue
        ac = np.correlate(f, f, "full")[len(f) - 1:]
        seg = ac[lo:hi]
        if len(seg) == 0:
            continue
        k = int(np.argmax(seg))
        if seg[k] > 0.45 * ac[0]:
            vals.append(sr / (lo + k))
    return float(np.median(vals)) if len(vals) >= 3 else None


# ------------------------------------------------------------------ speech / music profile
def window_features(x: np.ndarray, sr: int = SR_SPEECH) -> dict:
    x = x.astype(np.float32) / 32768.0 if x.dtype == np.int16 else x.astype(np.float32)
    fl, hop = int(0.025 * sr), int(0.010 * sr)
    fr = _frames(x, fl, hop)
    rms = np.sqrt((fr ** 2).mean(1) + 1e-12)
    zcr = (np.abs(np.diff(np.sign(fr), axis=1)) > 0).mean(1)
    peak = np.percentile(rms, 95) + 1e-9
    low = float((rms < peak * 0.05).mean())  # ~ -26 dB below the loud frames
    env = rms - rms.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env)))) ** 2
    fr_hz = np.fft.rfftfreq(len(env), d=hop / sr)
    band = spec[(fr_hz >= 2.5) & (fr_hz <= 7)].sum() / (spec[(fr_hz >= 0.5) & (fr_hz <= 30)].sum() + 1e-12)
    # beat regularity of the onset envelope
    on = np.maximum(0, np.diff(rms))
    ac = np.correlate(on - on.mean(), on - on.mean(), "full")[len(on) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lag = slice(int(0.3 / (hop / sr)), int(1.0 / (hop / sr)))
    beat = float(ac[lag].max()) if len(ac) > lag.stop else 0.0
    return {"mod": float(band), "low": low, "zcr_std": float(zcr.std()), "beat": beat, "rms": float(rms.mean())}


def speechiness(f: dict) -> float:
    """0 = music-like, 1 = speech-like (heuristic blend of syllabic modulation, pauses, ZCR variability, beat regularity)."""
    s = 0.0
    s += 0.35 * np.clip((f["mod"] - 0.08) / 0.25, 0, 1)
    s += 0.25 * np.clip((f["low"] - 0.03) / 0.20, 0, 1)
    s += 0.2 * np.clip((f["zcr_std"] - 0.03) / 0.07, 0, 1)
    s += 0.2 * np.clip(1 - (f["beat"] - 0.1) / 0.4, 0, 1)
    return float(s)


def profile_audio(pcm: np.ndarray, sr: int = SR_SPEECH, windows: int = 12, win_s: float = 15.0) -> dict:
    n = int(win_s * sr)
    total = len(pcm)
    if total < sr * 2:
        return {"speechiness": 0.5, "windows": [], "voiced_fraction": 0.0, "snr_db": None, "loudness_db": None, "clipping": 0.0}
    k = int(min(windows, max(1, total // n)))
    starts = np.linspace(0, max(0, total - n), k).astype(int)
    feats = [window_features(pcm[s:s + n], sr) for s in starts]
    scores = [speechiness(f) for f in feats]
    step = max(1, total // 2_000_000)                       # sample instead of converting the whole recording to float (memory)
    xs = pcm[::step].astype(np.float32) / 32768.0
    rms_all = float(np.sqrt((xs ** 2).mean() + 1e-12))
    n_fr = min(3000, max(1, (total - 400) // 800))
    fs_ = np.linspace(0, max(0, total - 400), n_fr).astype(np.int64)
    fr = pcm[fs_[:, None] + np.arange(400)[None, :]].astype(np.float32) / 32768.0
    fr_rms = np.sqrt((fr ** 2).mean(1) + 1e-12)
    noise, sig = np.percentile(fr_rms, 10), np.percentile(fr_rms, 90)
    return {
        "speechiness": float(np.mean(scores)),
        "window_scores": [round(s, 2) for s in scores],
        "speech_windows": float(np.mean([s >= 0.55 for s in scores])),
        "music_windows": float(np.mean([s <= 0.35 for s in scores])),
        "loudness_db": round(20 * np.log10(rms_all), 1),
        "snr_db": round(float(20 * np.log10(sig / (noise + 1e-9))), 1),
        "clipping": round(float((np.abs(pcm[:: max(1, total // 1_000_000)].astype(np.float32) / 32768.0) > 0.999).mean()), 4),
        "window_starts_s": [round(float(s) / sr, 1) for s in starts],
        "features": {k_: round(float(np.mean([f[k_] for f in feats])), 3) for k_ in feats[0]},
    }


# ------------------------------------------------------------------ speaker clustering (experimental)
def _kmeans(X: np.ndarray, k: int, seed: int = 0, iters: int = 40) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    c = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d = np.min([((X - ci) ** 2).sum(1) for ci in c], axis=0)
        c.append(X[rng.choice(len(X), p=d / d.sum())] if d.sum() > 0 else X[rng.integers(len(X))])
    c = np.array(c)
    lab = np.zeros(len(X), int)
    for _ in range(iters):
        lab = ((X[:, None, :] - c[None]) ** 2).sum(2).argmin(1)
        nc = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(nc, c):
            break
        c = nc
    return lab, c


def _silhouette(X: np.ndarray, lab: np.ndarray) -> float:
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(2))
    s = []
    for i in range(len(X)):
        same = (lab == lab[i])
        same[i] = False
        if not same.any():
            continue
        a = D[i, same].mean()
        b = min(D[i, lab == j].mean() for j in set(lab) if j != lab[i])
        s.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(s)) if s else 0.0


def cluster_speakers(pcm: np.ndarray, segments: list[dict], sr: int = SR_SPEECH, max_speakers: int = 4) -> dict:
    """Return {'labels': {seg_idx: 'Speaker N'}, 'n': int, 'confidence': float, 'note': str}. Single speaker => labels empty."""
    feats, idxs = [], []
    for i, s in enumerate(segments):
        if s["end"] - s["start"] < 1.2 or s.get("kind") == "gap":
            continue
        a, b = int(s["start"] * sr), int(min(s["end"], s["start"] + 12) * sr)
        x = pcm[a:b].astype(np.float32) / 32768.0
        if len(x) < sr:
            continue
        m = mfcc(x, sr)[:, 1:13]
        f0 = f0_median(x, sr)
        feats.append(np.concatenate([m.mean(0), [np.log(f0) * 4 if f0 else np.nan]]))
        idxs.append(i)
    if len(feats) < 6:
        return {"labels": {}, "n": 1, "confidence": 0.0, "note": "too little speech to separate speakers"}
    X = np.array(feats)
    col_med = np.nanmedian(X[:, -1])
    X[np.isnan(X[:, -1]), -1] = col_med if not np.isnan(col_med) else 0
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    best = (0.0, 1, None)
    for k in range(2, min(max_speakers, len(Z) // 3) + 1):
        for seed in range(3):
            lab, _ = _kmeans(Z, k, seed)
            if len(set(lab)) < k:
                continue
            share = np.bincount(lab) / len(lab)
            if share.min() < 0.10:
                continue
            sil = _silhouette(Z, lab)
            if sil > best[0]:
                best = (sil, k, lab)
    sil, k, lab = best
    if k == 1 or sil < 0.35 or lab is None:
        return {"labels": {}, "n": 1, "confidence": float(sil), "note": "no clearly separable voices found (treated as one speaker)"}
    # name speakers by order of first appearance, then spread labels to short segments from their neighbours
    order: dict[int, int] = {}
    for l_ in lab:
        order.setdefault(int(l_), len(order) + 1)
    labels = {idxs[j]: f"Speaker {order[int(lab[j])]}" for j in range(len(idxs))}
    last = None
    for i, s in enumerate(segments):
        if i in labels:
            last = labels[i]
        elif last:
            labels[i] = last
    return {"labels": labels, "n": k, "confidence": float(sil), "note": "acoustic clustering (experimental); speaker identities are not known"}


# ------------------------------------------------------------------ music analysis
KRUM_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KRUM_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def chroma_from_mag(S: np.ndarray, sr: int, n_fft: int) -> np.ndarray:
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    ok = (freqs >= 55) & (freqs <= 2000)
    pc = (np.round(12 * np.log2(freqs[ok] / 440.0) + 69).astype(int)) % 12
    C = np.zeros((S.shape[0], 12), dtype=np.float32)
    P = S[:, ok] ** 2
    for p in range(12):
        C[:, p] = P[:, pc == p].sum(1)
    return C / (C.sum(1, keepdims=True) + 1e-9)


def estimate_tempo(onset: np.ndarray, fps: float) -> tuple[float, float]:
    o = onset - onset.mean()
    n = len(o)
    if n < fps * 4:
        return 0.0, 0.0
    f = np.fft.rfft(o, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0] + 1e-9
    bpms = np.arange(60, 200)
    lags = (60.0 * fps / bpms).astype(int)
    lags = np.clip(lags, 1, n - 1)
    prior = np.exp(-0.5 * (np.log2(bpms / 115.0) / 0.9) ** 2)
    score = ac[lags] * prior
    k = int(np.argmax(score))
    return float(bpms[k]), float(max(0.0, ac[lags[k]]))


def analyse_music(pcm22k: np.ndarray, sr: int = 22050, lyric_spans: list[tuple[float, float]] | None = None) -> dict:
    x = pcm22k.astype(np.float32) / 32768.0
    dur = len(x) / sr
    n_fft, hop = 2048, 512
    S = stft_mag(x, n_fft, hop)
    fps = sr / hop
    mel = np.log(S ** 2 @ mel_fb(sr, n_fft, 24).T + 1e-8)
    onset = np.maximum(0, np.diff(mel, axis=0)).sum(1)
    tempo, tempo_strength = estimate_tempo(onset, fps)
    chroma = chroma_from_mag(S, sr, n_fft)
    mean_c = chroma.mean(0)
    best = (-2.0, 0, "major")
    for mode, prof in (("major", KRUM_MAJ), ("minor", KRUM_MIN)):
        for t in range(12):
            r = float(np.corrcoef(mean_c, np.roll(prof, t))[0, 1])
            if r > best[0]:
                best = (r, t, mode)
    rms = np.sqrt((_frames(x, 2048, 512) ** 2).mean(1))
    centroid = float(((S * np.fft.rfftfreq(n_fft, 1 / sr)).sum(1) / (S.sum(1) + 1e-9)).mean())
    flat = float(np.exp(np.log(S + 1e-9).mean(1) - np.log(S.mean(1) + 1e-9)).mean())
    low_ratio = float((S[:, : int(250 / (sr / n_fft))] ** 2).sum() / ((S ** 2).sum() + 1e-9))
    high_ratio = float((S[:, int(4000 / (sr / n_fft)):] ** 2).sum() / ((S ** 2).sum() + 1e-9))
    onset_rate = float((onset > onset.mean() + onset.std()).sum() / dur)
    # energy curve at 1 point per second (for charts)
    sec = int(dur)
    e = np.array([rms[int(i * fps):int((i + 1) * fps) + 1].mean() if int(i * fps) < len(rms) else 0 for i in range(sec)]) if sec else np.zeros(1)
    e_norm = (e / (e.max() + 1e-9)).round(3).tolist()

    # ---- structure via self-similarity novelty
    seg_fps = 4.0
    step = max(1, int(round(fps / seg_fps)))
    feat = np.concatenate([(mel - mel.mean(0)) / (mel.std(0) + 1e-6), (chroma - chroma.mean(0)) / (chroma.std(0) + 1e-6) * 1.5], axis=1)
    k = np.ones(step * 2) / (step * 2)
    sm = np.apply_along_axis(lambda c: np.convolve(c, k, "same"), 0, feat)[::step]
    nrm = np.linalg.norm(sm, axis=1, keepdims=True) + 1e-9
    U = sm / nrm
    n = len(U)
    boundaries = [0.0]
    half = int(6 * seg_fps)
    if n > 2 * half + 4 and dur >= 20:
        ssm = U @ U.T
        g = np.arange(-half, half)
        kern = np.sign(g[:, None] + 0.5) * np.sign(g[None, :] + 0.5) * np.exp(-((g[:, None] / half) ** 2 + (g[None, :] / half) ** 2))
        nov = np.zeros(n)
        for i in range(half, n - half):
            nov[i] = (ssm[i - half:i + half, i - half:i + half] * kern).sum()
        nov = np.maximum(nov, 0)
        thr = nov.mean() + 0.6 * nov.std()
        min_d = int(8 * seg_fps)
        cand = [i for i in range(1, n - 1) if nov[i] >= thr and nov[i] >= nov[max(0, i - 3):i + 4].max()]
        cand.sort(key=lambda i: -nov[i])
        chosen: list[int] = []
        for i in cand:
            if all(abs(i - j) >= min_d for j in chosen) and i / seg_fps > 6 and (n - i) / seg_fps > 6:
                chosen.append(i)
            if len(chosen) >= max(2, int(dur / 18)):
                break
        boundaries += sorted(i / seg_fps for i in chosen)
    boundaries.append(dur)
    segs = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        ia, ib = int(a * seg_fps), max(int(a * seg_fps) + 1, int(b * seg_fps))
        v = U[ia:ib].mean(0)
        segs.append({"start": round(a, 2), "end": round(b, 2), "vec": v / (np.linalg.norm(v) + 1e-9),
                     "energy": float(rms[int(a * fps):max(int(a * fps) + 1, int(b * fps))].mean())})
    # cluster repeated sections
    labels: list[int] = []
    centers: list[np.ndarray] = []
    for s in segs:
        sims = [float(s["vec"] @ c) for c in centers]
        if sims and max(sims) > 0.80:
            labels.append(int(np.argmax(sims)))
        else:
            centers.append(s["vec"])
            labels.append(len(centers) - 1)
    emax = max(s["energy"] for s in segs) + 1e-9
    out_segs = []
    for s, l_ in zip(segs, labels):
        vocal = None
        if lyric_spans is not None:
            ov = sum(max(0, min(s["end"], b) - max(s["start"], a)) for a, b in lyric_spans)
            vocal = round(ov / max(0.1, s["end"] - s["start"]), 2)
        out_segs.append({"start": s["start"], "end": s["end"], "cluster": chr(65 + l_ % 26), "energy": round(s["energy"] / emax, 2), "vocal_ratio": vocal})
    return {
        "duration": round(dur, 1), "tempo_bpm": round(tempo, 1), "tempo_confidence": round(tempo_strength, 2),
        "key": f"{NOTES[best[1]]} {best[2]}", "key_confidence": round(best[0], 2), "mode": best[2],
        "energy_mean": round(float(rms.mean()), 4), "energy_curve": e_norm, "dynamic_range": round(float(np.percentile(rms, 95) / (np.percentile(rms, 10) + 1e-6)), 1),
        "brightness_hz": round(centroid), "noisiness": round(flat, 3), "bass_share": round(low_ratio, 3), "treble_share": round(high_ratio, 4),
        "onset_rate_per_s": round(onset_rate, 2), "structure": out_segs,
    }
