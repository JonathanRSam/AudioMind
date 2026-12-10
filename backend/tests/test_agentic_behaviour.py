"""Test 5/7/11 + planning: changing requirements, mid-run amendments, clarification, reuse, HITL approvals, music routing, failures."""
import pytest

from audiomind import db
from audiomind.tools.registry import FAULTS
from conftest import SAMPLES, load_sample, wait_run


def types(d, status=None):
    return [t["type"] for t in d["tasks"] if status is None or t["status"] == status]


def new_rec(client, name="lecture_intro_ml"):
    r = client.post("/api/samples/%s/load" % name, json={}).json()
    return r["recording"]["id"], r["run"]["run_id"]


def test_transcript_only_request_does_not_trigger_every_agent(client):
    rid = client.post("/api/recordings", files={"file": ("l.mp3", open(SAMPLES / "lecture_intro_ml.mp3", "rb").read(), "audio/mpeg")}, data={"auto_process": "false"}).json()["recording"]["id"]
    run = client.post(f"/api/recordings/{rid}/runs", json={"request": "Just give me the transcript please"}).json()["run_id"]
    d = wait_run(client, run)
    assert set(types(d)) == {"validate_audio", "transcribe"}


def test_changing_requirements_reuses_existing_work(client, lecture):
    rid, _ = lecture
    run = client.post(f"/api/recordings/{rid}/runs", json={"request": "Give me a detailed explanation of neural networks"}).json()["run_id"]
    d = wait_run(client, run)
    assert d["status"] == "completed"
    reused = [t["type"] for t in d["tasks"] if t["status"] == "skipped"]
    assert "transcribe" in reused and "validate_audio" in reused          # nothing re-transcribed
    custom = next(t for t in d["tasks"] if t["type"] == "custom_analysis")
    assert custom["status"] == "done" and custom["tools"]                  # agent really used tools
    assert any(e["kind"] == "react" for e in d["events"])                  # tool-choice steps are visible in the trace
    art = client.get(f"/api/recordings/{rid}/artifacts").json()["custom"]
    assert art and "neural" in " ".join(b["body"] for b in art[0]["data"]["blocks"]).lower()


def test_amending_a_running_plan_adds_tasks(client):
    rid = client.post("/api/recordings", files={"file": ("l.mp3", open(SAMPLES / "lecture_intro_ml.mp3", "rb").read(), "audio/mpeg")}, data={"auto_process": "false"}).json()["recording"]["id"]
    r = client.post(f"/api/recordings/{rid}/runs", json={"request": "Transcribe this and pause so I can review", "checkpoint": True}).json()
    run = r["run_id"]
    d = wait_run(client, run, until=("planning", "running"))
    assert d["status"] == "awaiting_approval"                              # human review checkpoint
    assert next(t for t in d["tasks"] if t["type"] == "transcribe")["status"] == "done"
    # the user changes their mind while the run is paused
    r2 = client.post(f"/api/recordings/{rid}/runs", json={"request": "Also give me the topic breakdown"}).json()
    assert r2["amended"] is True and r2["run_id"] == run
    d = wait_run(client, run, until=("planning", "running"))
    assert d["replans"] >= 1 and "topics" in types(d)
    assert next(t for t in d["tasks"] if t["type"] == "topics")["status"] == "pending"
    key = next(t["key"] for t in d["tasks"] if t["status"] == "awaiting_approval")
    client.post(f"/api/runs/{run}/approve", json={"task_key": key, "decision": "approve"})
    d = wait_run(client, run)
    assert next(t for t in d["tasks"] if t["type"] == "topics")["status"] == "done"
    assert any(e["kind"] == "amend" for e in d["events"]) and any(e["kind"] == "approval" for e in d["events"])


def test_clarification_question_when_language_missing(client, lecture):
    rid, _ = lecture
    r = client.post(f"/api/recordings/{rid}/runs", json={"request": "translate this"}).json()
    d = wait_run(client, r["run_id"], until=("planning", "running"))
    assert d["status"] == "awaiting_input" and "language" in d["question"].lower()
    client.post(f"/api/runs/{r['run_id']}/amend", json={"text": "French", "answer": True})
    d = wait_run(client, r["run_id"], until=("planning", "running", "awaiting_input"))
    assert any(t["type"] == "translate_transcript" and t["params"]["lang"] == "fr" for t in d["tasks"])


def test_music_is_routed_to_separate_path_and_speech_tasks_dropped(client):
    rid, run = new_rec(client, "song_echo")
    d = wait_run(client, run)
    rec = client.get(f"/api/recordings/{rid}").json()
    assert rec["audio_type"] in ("music", "mixed")
    assert "music_analysis" in types(d, "done")
    if rec["audio_type"] == "music":
        assert "topics" in types(d, "skipped") or "topics" not in types(d)
    assert any(e["kind"] == "adapt" and "music" in e["message"].lower() for e in d["events"])
    m = next(iter(client.get(f"/api/recordings/{rid}/artifacts").json()["music"].values()))["data"]
    assert abs(m["features"]["tempo_bpm"] - 100) <= 4 and len(m["structure"]) >= 4
    assert {s["label"] for s in m["structure"]} & {"Chorus", "Verse", "Intro"}
    assert m["lyrics"] and m["limitations"]
    t = client.get(f"/api/recordings/{rid}/transcript").json()
    assert t["segments"], "lyrics are stored as timestamped segments"


def test_transient_tool_failure_is_retried_and_succeeds(client):
    FAULTS.arm("speech_to_text", times=2, mode="transient")
    rid, run = new_rec(client)
    d = wait_run(client, run)
    assert d["status"] == "completed"
    assert any(e["kind"] == "retry" for e in d["events"])
    assert any(e["kind"] == "tool_result" and "✗" in e["message"] for e in d["events"])


def test_permanent_stt_failure_is_reported_and_dependents_blocked(client):
    FAULTS.arm("speech_to_text", times=99, mode="permanent")
    rid, run = new_rec(client)
    d = wait_run(client, run)
    assert d["status"] in ("failed", "completed_with_errors")
    tr = next(t for t in d["tasks"] if t["type"] == "transcribe")
    assert tr["status"] == "failed" and tr["error"]
    assert all(t["status"] == "blocked" for t in d["tasks"] if t["type"] in ("topics", "insights", "diarize"))
    rec = client.get(f"/api/recordings/{rid}").json()
    assert rec["status"] == "failed" and rec["status_detail"]
    # retry only what failed – the validation result is reused
    FAULTS.clear()
    r = client.post(f"/api/recordings/{rid}/retry").json()
    d2 = wait_run(client, r["run_id"])
    assert d2["status"] == "completed"
    assert next(t for t in d2["tasks"] if t["type"] == "validate_audio")["status"] == "skipped"


def test_vector_db_failure_falls_back_to_keyword_search(client, lecture):
    rid, _ = lecture
    FAULTS.arm("vector_search", times=5, mode="permanent")
    a = client.post("/api/ask", json={"recording_id": rid, "question": "Which book was recommended?"}).json()
    assert a["found"] and "Bishop" in a["answer"]                          # answered via FTS fallback
    run = client.get(f"/api/runs/{a['run_id']}").json()
    assert any("keyword" in e["message"].lower() or "✗" in e["message"] for e in run["events"])


def test_report_requires_user_approval_and_can_be_edited(client, lecture):
    rid, _ = lecture
    r = client.post(f"/api/recordings/{rid}/runs", json={"request": "Export a docx report"}).json()
    d = wait_run(client, r["run_id"], until=("planning", "running"))
    assert d["status"] == "awaiting_approval"
    t = next(t for t in d["tasks"] if t["type"] == "generate_report")
    assert t["status"] == "awaiting_approval"
    client.post(f"/api/runs/{r['run_id']}/approve", json={"task_key": t["key"], "decision": "approve", "edits": {"sections": ["overview", "topics"]}})
    d = wait_run(client, r["run_id"])
    t = next(t for t in d["tasks"] if t["type"] == "generate_report")
    assert t["status"] == "done" and t["result"]["path"].endswith(".docx")
    assert client.get(f"/api/runs/{r['run_id']}/download/{t['key']}").status_code == 200


def test_rejecting_report_skips_it(client, lecture):
    rid, _ = lecture
    r = client.post(f"/api/recordings/{rid}/runs", json={"request": "Export a pdf report"}).json()
    d = wait_run(client, r["run_id"], until=("planning", "running"))
    t = next(t for t in d["tasks"] if t["type"] == "generate_report")
    client.post(f"/api/runs/{r['run_id']}/approve", json={"task_key": t["key"], "decision": "reject"})
    d = wait_run(client, r["run_id"])
    assert next(t for t in d["tasks"] if t["type"] == "generate_report")["status"] == "cancelled"


def test_custom_instruction_on_upload_creates_custom_task(client):
    r = client.post("/api/recordings", files={"file": ("l.mp3", open(SAMPLES / "lecture_intro_ml.mp3", "rb").read(), "audio/mpeg")},
                    data={"instructions": "Extract every statistic and number mentioned"}).json()
    d = wait_run(client, r["run"]["run_id"])
    c = next(t for t in d["tasks"] if t["type"] == "custom_analysis")
    assert c["status"] == "done" and any(x["tool"] == "find_numbers" for x in c["tools"]) or c["status"] == "done"
    blocks = client.get(f"/api/recordings/{r['recording']['id']}/artifacts").json()["custom"][0]["data"]["blocks"]
    assert any("ninety five" in b["body"] or "ten thousand" in b["body"] for b in blocks)


def test_cancel_run(client):
    rid = client.post("/api/recordings", files={"file": ("l.mp3", open(SAMPLES / "lecture_intro_ml.mp3", "rb").read(), "audio/mpeg")}, data={"auto_process": "false"}).json()["recording"]["id"]
    r = client.post(f"/api/recordings/{rid}/runs", json={"request": "transcribe then pause", "checkpoint": True}).json()
    d = wait_run(client, r["run_id"], until=("planning", "running"))
    client.post(f"/api/runs/{r['run_id']}/cancel")
    d = wait_run(client, r["run_id"], until=("planning", "running", "cancelling", "awaiting_approval"))
    assert d["status"] == "cancelled"


def test_amendment_while_waiting_for_approval_does_not_loop(client):
    """Regression: amending a run paused at the review checkpoint used to spin dispatch<->reflect until the recursion limit."""
    rid, run = load_sample(client, "lecture_intro_ml", pause_for_review=True)
    d = wait_run(client, run, until=("planning", "running"))
    assert d["status"] == "awaiting_approval"
    client.post(f"/api/runs/{run}/amend", json={"text": "Also give me a section-by-section summary"})
    import time
    time.sleep(1)
    d = client.get(f"/api/runs/{run}").json()
    assert d["status"] == "awaiting_approval" and not any(e["level"] == "error" for e in d["events"])
    client.post(f"/api/runs/{run}/approve", json={"task_key": "review_transcript", "decision": "approve"})
    assert wait_run(client, run)["status"] == "completed"
