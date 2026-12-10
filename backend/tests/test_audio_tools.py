import json
from pathlib import Path

import numpy as np
import pytest

from audiomind.tools import audio, dsp
from conftest import SAMPLES


def truth(name):
    return json.loads((SAMPLES / f"{name}.truth.json").read_text())


def test_probe_reports_metadata():
    m = audio.probe(str(SAMPLES / "lecture_intro_ml.mp3"))
    assert abs(m["duration"] - truth("lecture_intro_ml")["duration"]) < 0.5
    assert m["sample_rate"] > 0 and m["channels"] >= 1


def test_probe_rejects_non_audio(tmp_path):
    f = tmp_path / "fake.mp3"
    f.write_bytes(b"this is not audio at all" * 100)
    with pytest.raises(audio.AudioError):
        audio.probe(str(f))


def test_chunk_planning_cuts_at_silence_and_covers_everything():
    plan = audio.plan_chunks(3600, 600, [(598, 600), (1203, 1205), (1790, 1792)])
    assert plan[0][0] == 0 and abs(plan[-1][1] - 3600) < 1e-6
    assert all(abs(a[1] - b[0]) < 1e-6 for a, b in zip(plan, plan[1:]))  # contiguous
    assert len(plan) >= 6 and plan[0][1] == 599.0  # first cut at the silence mid-point


def test_speech_vs_music_profile():
    sp = dsp.profile_audio(audio.decode_pcm(str(SAMPLES / "lecture_intro_ml.mp3"), 16000))["speechiness"]
    mu = dsp.profile_audio(audio.decode_pcm(str(SAMPLES / "song_echo.mp3"), 16000))["speechiness"]
    assert sp > 0.62 > 0.45 > mu


def test_speaker_clustering_separates_two_voices():
    t = truth("interview_remote_work")
    res = dsp.cluster_speakers(audio.decode_pcm(str(SAMPLES / "interview_remote_work.mp3"), 16000), t["segments"])
    assert res["n"] == 2
    labels = [res["labels"][i] for i in range(len(t["segments"]))]
    gt = [s["speaker"] for s in t["segments"]]
    # labels must be a consistent relabelling of the ground truth
    pairs = {(a, b) for a, b in zip(labels, gt)}
    assert len(pairs) == 2


def test_single_speaker_is_not_split():
    t = truth("lecture_intro_ml")
    res = dsp.cluster_speakers(audio.decode_pcm(str(SAMPLES / "lecture_intro_ml.mp3"), 16000), t["segments"])
    assert res["n"] == 1


def test_music_features_tempo_and_structure():
    t = truth("song_echo")
    m = dsp.analyse_music(audio.decode_pcm(str(SAMPLES / "song_echo.mp3"), 22050))
    assert abs(m["tempo_bpm"] - t["tempo_bpm"]) <= 4
    assert len(m["structure"]) >= 4
    # at least half of the true section boundaries are found within 6 s
    true_b = [s["start"] for s in t["structure"][1:]]
    found = [s["start"] for s in m["structure"][1:]]
    hits = sum(any(abs(a - b) < 6 for b in found) for a in true_b)
    assert hits >= len(true_b) // 2
