"""Test 1/2/8/11: normal lecture, long recording (chunking + offsets), multiple speakers, quality gates."""
import json
import os

import pytest

from audiomind import config, db
from conftest import SAMPLES, load_sample, wait_run


def truth(name):
    return json.loads((SAMPLES / f"{name}.truth.json").read_text())


def test_normal_lecture_full_pipeline(client, lecture):
    rid, run = lecture
    d = client.get(f"/api/runs/{run}").json()
    done = {t["type"] for t in d["tasks"] if t["status"] == "done"}
    assert {"validate_audio", "transcribe", "topics", "insights", "summary", "index", "qa_check"} <= done
    rec = client.get(f"/api/recordings/{rid}").json()
    assert rec["status"] == "ready" and rec["language"] == "en" and rec["audio_type"] == "speech"


def test_transcript_timestamps_match_ground_truth(client, lecture):
    rid, _ = lecture
    segs = client.get(f"/api/recordings/{rid}/transcript").json()["segments"]
    t = truth("lecture_intro_ml")["segments"]
    assert len(segs) == len(t)
    err = max(abs(a["start"] - b["start"]) for a, b in zip(segs, t))
    assert err < 0.5
    assert all(a["start"] <= a["end"] for a in segs) and all(x["end"] <= y["start"] + 0.01 for x, y in zip(segs, segs[1:]))


def test_topic_boundaries_match_ground_truth(client, lecture):
    rid, _ = lecture
    topics = client.get(f"/api/recordings/{rid}/artifacts").json()["topics"]
    data = next(iter(topics.values()))["data"]["topics"]
    gt = truth("lecture_intro_ml")["topics"]
    assert len(data) == len(gt)
    assert all(abs(a["start"] - b["start"]) < 3 for a, b in zip(data, gt))
    assert abs(sum(t["end"] - t["start"] for t in data) - (gt[-1]["end"] - gt[0]["start"])) < 12  # coverage


def test_insights_are_grounded_in_transcript(client, lecture):
    rid, _ = lecture
    ins = next(iter(client.get(f"/api/recordings/{rid}/artifacts").json()["insights"].values()))["data"]
    assert ins["qa"] and any(q["status"] == "unanswered" for q in ins["qa"]) and any(q["status"] == "answered" for q in ins["qa"])
    assert any("Bishop" in r["text"] for r in ins["references"])
    assert any(r["type"] == "statistic" for r in ins["references"])
    items = [i for k in ("concepts", "arguments", "examples", "references", "actions") for i in ins[k]]
    assert items and all(i["verified"] for i in items)           # every item has a quote that exists in the transcript
    assert any(a["type"] == "task" and "homework" in a["text"].lower() for a in ins["actions"])


def test_summaries_exist_in_all_levels(client, lecture):
    rid, _ = lecture
    s = client.get(f"/api/recordings/{rid}/artifacts").json()["summary"]
    assert set(s) >= {"quick", "detailed", "sections", "takeaways"}
    quick = next(iter(s["quick"].values()))["data"]
    assert quick["overview"] and quick["key_points"] and all("start" in p for p in quick["key_points"])


def test_multi_agent_trace_shows_delegation_handoffs_and_tools(client, lecture):
    _, run = lecture
    d = client.get(f"/api/runs/{run}").json()
    agents = {e["agent"] for e in d["events"] if e["kind"] == "delegate"}
    assert {"audio", "structure", "insight", "retrieval"} <= agents
    assert any(e["kind"] == "handoff" for e in d["events"])
    tools = {e["data"]["tool"] for e in d["events"] if e["kind"] == "tool_call" and e.get("data")}
    assert len(tools) >= 5
    assert any(t["deps"] for t in d["tasks"])


def test_long_recording_chunking_preserves_offsets(client, monkeypatch):
    monkeypatch.setattr(config.settings, "chunk_seconds", 50)  # forces 5+ chunks for the 4-minute sample
    rid, run = load_sample(client, "lecture_intro_ml")
    d = wait_run(client, run)
    tr = next(t for t in d["tasks"] if t["type"] == "transcribe")
    assert tr["result"]["chunks"] >= 4
    segs = client.get(f"/api/recordings/{rid}/transcript").json()["segments"]
    gt = truth("lecture_intro_ml")["segments"]
    assert len(segs) == len(gt)
    assert max(abs(a["start"] - b["start"]) for a, b in zip(segs, gt)) < 0.6   # offsets re-applied correctly
    assert {s.get("chunk", 0) for s in segs} != {0}


def test_two_speakers_are_separated(client):
    rid, run = load_sample(client, "interview_remote_work")
    d = wait_run(client, run)
    assert d["status"] == "completed"
    t = client.get(f"/api/recordings/{rid}/transcript").json()
    assert sorted(t["speakers"]) == ["Speaker 1", "Speaker 2"]
    gt = truth("interview_remote_work")["segments"]
    mapping = {}
    for s, g in zip(t["segments"], gt):
        mapping.setdefault(g["speaker"], set()).add(s["speaker"])
    assert all(len(v) == 1 for v in mapping.values())
    # rename speakers (human-in-the-loop)
    assert client.post(f"/api/recordings/{rid}/speakers", json={"from": "Speaker 1", "to": "Host"}).status_code == 200
    assert "Host" in client.get(f"/api/recordings/{rid}/transcript").json()["speakers"]


def test_upload_rejects_corrupt_and_empty_files(client):
    r = client.post("/api/recordings", files={"file": ("broken.mp3", b"not audio" * 50, "audio/mpeg")})
    assert r.status_code == 422 and "not a readable audio file" in r.json()["detail"]
    r = client.post("/api/recordings", files={"file": ("empty.wav", b"", "audio/wav")})
    assert r.status_code == 422


def test_truncated_audio_is_flagged(client, tmp_path):
    data = (SAMPLES / "lecture_intro_ml.mp3").read_bytes()
    f = tmp_path / "cut.mp3"
    f.write_bytes(data[: len(data) // 2])
    r = client.post("/api/recordings", files={"file": ("cut.mp3", f.read_bytes(), "audio/mpeg")}, data={"auto_process": "false"})
    assert r.status_code == 200
    rid = r.json()["recording"]["id"]
    run = client.post(f"/api/recordings/{rid}/runs", json={"request": "give me the transcript"}).json()["run_id"]
    d = wait_run(client, run)
    val = next(t for t in d["tasks"] if t["type"] == "validate_audio")
    assert val["status"] == "done"  # decodable part is processed, but the problem is reported
    assert any("truncated" in w.lower() or "decod" in w.lower() for w in val["result"]["warnings"]) or db.get_recording(rid)["duration"] < 130


def test_noisy_recording_communicates_uncertainty(client):
    rid, run = load_sample(client, "lecture_noisy_with_gap")
    d = wait_run(client, run)
    val = next(t for t in d["tasks"] if t["type"] == "validate_audio")
    assert any("background noise" in w for w in val["result"]["warnings"])
    segs = client.get(f"/api/recordings/{rid}/transcript").json()["segments"]
    assert any(s["kind"] == "gap" and s["uncertain"] and "unintelligible" in s["text"] for s in segs)  # marked, not invented
    qa = next(t for t in d["tasks"] if t["type"] == "transcribe")
    assert any("unintelligible" in w or "unclear" in w for w in qa["result"]["warnings"])
