import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

TMP = tempfile.mkdtemp(prefix="audiomind_test_")
os.environ["AUDIOMIND_DATA_DIR"] = TMP
os.environ["AUDIOMIND_PROVIDER"] = "offline"
os.environ["AUDIOMIND_EMBEDDINGS"] = "hash"
os.environ["AUDIOMIND_TASK_RETRIES"] = "2"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[2] / "samples"


@pytest.fixture(scope="session", autouse=True)
def _cleanup():
    yield
    shutil.rmtree(TMP, ignore_errors=True)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from audiomind.api.app import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _reset_faults():
    from audiomind.tools.registry import FAULTS
    FAULTS.clear()
    yield
    FAULTS.clear()


def wait_run(client, run_id, timeout=120, until=("planning", "running", "cancelling")):
    t0 = time.time()
    while time.time() - t0 < timeout:
        d = client.get(f"/api/runs/{run_id}").json()
        if d["status"] not in until:
            return d
        time.sleep(0.3)
    raise AssertionError(f"run {run_id} did not finish: {d['status']}")


def load_sample(client, name, **body):
    r = client.post(f"/api/samples/{name}/load", json=body)
    assert r.status_code == 200, r.text
    return r.json()["recording"]["id"], r.json()["run"]["run_id"]


@pytest.fixture(scope="session")
def lecture(client):
    rid, run = load_sample(client, "lecture_intro_ml")
    d = wait_run(client, run)
    assert d["status"] == "completed", d["summary"]
    return rid, run
