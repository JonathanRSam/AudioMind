"""Test 3/4/9: translation (full transcript, summary, structured), multilingual QA, corrections, cross-recording search, feedback, exports."""
import json
import pytest

from audiomind import db
from audiomind.llm import set_llm, get_llm
from conftest import SAMPLES, load_sample, wait_run
from fakes import ScriptedLLM


@pytest.fixture()
def scripted():
    old = get_llm()
    set_llm(ScriptedLLM())
    yield
    set_llm(old)


def test_offline_mode_reports_translation_unavailable_instead_of_faking(client, lecture):
    rid, _ = lecture
    r = client.post(f"/api/recordings/{rid}/translate-selection", json={"lang": "fr", "texts": ["hello"]})
    assert r.status_code == 503 and "language model" in r.json()["detail"].lower()


def test_full_translation_preserves_structure_and_timestamps(client, lecture, scripted):
    rid, _ = lecture
    r = client.post(f"/api/recordings/{rid}/runs", json={"request": "Translate the transcript, topics and key information into French"}).json()
    d = wait_run(client, r["run_id"])
    assert d["status"] == "completed", d["summary"]
    t = client.get(f"/api/recordings/{rid}/transcript?lang=fr").json()
    assert all(s["translation"] and s["translation"].startswith("[fr] ") for s in t["segments"])
    assert [s["start"] for s in t["segments"]] == [s["start"] for s in client.get(f"/api/recordings/{rid}/transcript").json()["segments"]]
    assert any(s["translation_note"] for s in t["segments"])                       # uncertainty is communicated
    arts = client.get(f"/api/recordings/{rid}/artifacts").json()
    tp_fr = arts["topics"]["fr"]["data"]["topics"]
    tp_en = arts["topics"]["en"]["data"]["topics"]
    assert len(tp_fr) == len(tp_en) and all(a["title"].startswith("[fr]") for a in tp_fr)
    assert [a["start"] for a in tp_fr] == [a["start"] for a in tp_en] and all(a["id"] == b["id"] for a, b in zip(tp_fr, tp_en))   # ids/timestamps untouched
    ins_fr = arts["insights"]["fr"]["data"]
    assert ins_fr["concepts"] and all(c["quote"] and not c["quote"].startswith("[fr]") for c in ins_fr["concepts"])               # verbatim quotes are NOT translated
    assert arts["insights"]["fr"]["meta"]["translated_from"] == "en"


def test_translating_again_is_a_noop_and_correction_is_incremental(client, lecture, scripted):
    rid, _ = lecture
    r = client.post(f"/api/recordings/{rid}/runs", json={"request": "translate the transcript into French"}).json()
    d = wait_run(client, r["run_id"])
    assert next(t for t in d["tasks"] if t["type"] == "translate_transcript")["status"] == "skipped"       # reused
    # human correction → only that segment is re-translated
    assert client.patch(f"/api/recordings/{rid}/segments/2", json={"text": "Machine learning is a branch of artificial intelligence (corrected)."}).json()["changed"]
    r = client.post(f"/api/recordings/{rid}/runs", json={"request": "translate the transcript into French"}).json()
    d = wait_run(client, r["run_id"])
    tt = next(t for t in d["tasks"] if t["type"] == "translate_transcript")
    assert tt["status"] == "done" and tt["result"]["translated"] == 1
    seg = client.get(f"/api/recordings/{rid}/transcript?lang=fr").json()["segments"][2]
    assert "corrected" in seg["translation"] and seg["corrected"]


def test_summary_written_directly_in_target_language(client, lecture, scripted):
    rid, _ = lecture
    r = client.post(f"/api/recordings/{rid}/runs", json={"request": "Give me a detailed summary in Spanish"}).json()
    d = wait_run(client, r["run_id"])
    assert d["status"] == "completed"
    sm = client.get(f"/api/recordings/{rid}/artifacts").json()["summary"]
    assert any(v.startswith("detailed") and "es" in langs for v, langs in sm.items())


def test_translate_selection_and_side_by_side(client, lecture, scripted):
    rid, _ = lecture
    r = client.post(f"/api/recordings/{rid}/translate-selection", json={"lang": "de", "seg_idxs": [0, 1]}).json()
    assert [i["text"][:4] for i in r["items"]] == ["[de]", "[de]"]
    t = client.get(f"/api/recordings/{rid}/transcript?lang=de").json()["segments"]
    assert t[0]["translation"] and t[2]["translation"] is None                  # only the chosen portion was translated
    f = client.post(f"/api/recordings/{rid}/translate-selection", json={"lang": "de", "texts": ["Hello world"]}).json()
    assert f["items"][0]["text"] == "[de] Hello world"


def test_other_language_recording_detected_and_translated(client, scripted):
    rid, run = load_sample(client, "clase_fotosintesis_es", target_language="en")
    d = wait_run(client, run)
    rec = client.get(f"/api/recordings/{rid}").json()
    assert rec["language"] == "es" and rec["language_name"] == "Spanish"
    t = client.get(f"/api/recordings/{rid}/transcript?lang=en").json()
    assert t["segments"] and all(s["translation"] for s in t["segments"])


def test_multilingual_question_answering(client, lecture, scripted):
    rid, _ = lecture
    a = client.post("/api/ask", json={"recording_id": rid, "question": "ما هو الواجب المنزلي؟ homework", "answer_language": "ar"}).json()
    assert a["language"] == "ar" and a["answer"].startswith("[ar]")
    assert any(e["kind"] == "handoff" and "Translation" in e["message"] for e in client.get(f"/api/runs/{a['run_id']}").json()["events"])


def test_grounded_answers_cite_valid_timestamps_and_refuse_unsupported(client, lecture):
    rid, _ = lecture
    gt = json.loads((SAMPLES / "lecture_intro_ml.truth.json").read_text())
    hits = 0
    for qa in gt["qa"]:
        a = client.post("/api/ask", json={"recording_id": rid, "question": qa["q"], "conversation_id": "eval"}).json()
        want = set(qa["segments"])
        cited = {i for c in a["citations"] for i in range(c["seg_start"], c["seg_end"] + 1)}
        hits += bool(want & cited)
        for c in a["citations"]:
            assert 0 <= c["start"] <= c["end"] <= gt["duration"] + 1                # real timestamps
    assert hits / len(gt["qa"]) >= 0.8                                              # retrieval relevance (hit-rate)
    a = client.post("/api/ask", json={"recording_id": rid, "question": "Who won the football world cup?"}).json()
    assert a["found"] is False and not a["citations"]


def test_conversation_context_followup(client, lecture):
    rid, _ = lecture
    client.post("/api/ask", json={"recording_id": rid, "question": "What is backpropagation?", "conversation_id": "t-follow"})
    a = client.post("/api/ask", json={"recording_id": rid, "question": "Explain it in more detail", "conversation_id": "t-follow"}).json()
    assert "backpropagation" in a["standalone_question"].lower()
    assert len(client.get("/api/chat/t-follow").json()) == 4


def test_feedback_is_stored_and_used(client, lecture):
    rid, _ = lecture
    a = client.post("/api/ask", json={"recording_id": rid, "question": "What was the conclusion?"}).json()
    assert client.post(f"/api/messages/{a['id']}/feedback", json={"value": -1, "note": "Please be shorter"}).status_code == 200
    from audiomind.agents.common import feedback_hint
    assert "shorter" in feedback_hint(rid)


def test_cross_recording_search_and_multi_question(client, lecture):
    rid2, run = load_sample(client, "interview_remote_work")
    wait_run(client, run)
    rid1, _ = lecture
    res = client.post("/api/search", json={"query": "mentoring new hires in the office"}).json()["results"]
    assert res and res[0]["title"].startswith("Interview") and res[0]["matches"]
    res = client.post("/api/search", json={"query": "neural networks"}).json()["results"]
    assert res[0]["title"].startswith("Introduction to Machine")
    a = client.post("/api/ask", json={"recording_ids": [rid1, rid2], "question": "machine learning and mentoring"}).json()
    titles = {c["recording_title"] for c in a["citations"]}
    assert len(titles) == 2                                                           # evidence from both, clearly attributed


def test_exports_in_all_formats_including_rtl_and_cjk(client, lecture):
    rid, _ = lecture
    pv = client.post(f"/api/recordings/{rid}/report/preview", json={"sections": ["overview", "detailed_summary", "topics", "concepts", "qa", "actions", "transcript"]}).json()
    assert any(b["type"] == "h1" for b in pv["blocks"])
    pv["blocks"].append({"id": "x", "type": "p", "text": "مرحبا بالعالم · नमस्ते · 你好 · こんにちは", "include": True})
    for fmt, magic in (("pdf", b"%PDF"), ("docx", b"PK"), ("txt", b"")):
        for lang in ("en", "ar"):
            r = client.post(f"/api/recordings/{rid}/report/export", json={"blocks": pv["blocks"], "format": fmt, "lang": lang})
            assert r.status_code == 200 and r.content.startswith(magic) and len(r.content) > 500
    # blocks excluded by the user are not exported
    pv["blocks"][0]["include"] = False
    txt = client.post(f"/api/recordings/{rid}/report/export", json={"blocks": pv["blocks"], "format": "txt"}).content.decode()
    assert pv["blocks"][0]["text"] not in txt.split("\n")[0]


def test_library_organisation_and_deletion(client):
    rid, run = load_sample(client, "clase_fotosintesis_es")
    wait_run(client, run)
    f = client.post("/api/folders", json={"name": "Biology"}).json()
    client.patch(f"/api/recordings/{rid}", json={"title": "Photosynthesis class", "tags": ["bio", "es"], "folder_id": f["id"], "description": "demo"})
    assert [r["id"] for r in client.get("/api/recordings", params={"folder": f["id"]}).json()] == [rid]
    assert client.get("/api/recordings", params={"q": "Photosynthesis"}).json()[0]["id"] == rid
    assert client.get("/api/recordings", params={"language": "es", "status": "ready", "tag": "bio"}).json()
    assert not client.get("/api/recordings", params={"min_duration": 9999}).json()
    path = db.get_recording(rid)["stored_path"]
    assert client.delete(f"/api/recordings/{rid}").status_code == 200
    import os
    assert client.get(f"/api/recordings/{rid}").status_code == 404 and not os.path.exists(path)
    assert not db.q("SELECT 1 FROM segments WHERE recording_id=?", [rid])
