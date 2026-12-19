import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pytest
pytest.importorskip("flask")
import server                                   # noqa: E402
from test_genai import fake                     # noqa: E402
from revaware.generation.llm_client import MockLLMClient   # noqa: E402


@pytest.fixture()
def c():
    old = server._LLM
    server._LLM = MockLLMClient(fake)
    server.app.config["GENAI_CALIB"] = os.path.join(os.path.dirname(__file__), "no_such_calibration.json")      # hermetic: ignore any calibration file on disk
    yield server.app.test_client()
    server.app.config.pop("GENAI_CALIB", None); server._LLM = old


def test_no_model_gives_clear_503():
    old, err = server._LLM, server._LLM_ERR
    server._LLM, server._LLM_ERR = None, "no_key"
    try:
        r = server.app.test_client().post("/api/genai/session", json=dict(preset="revimpact_v0.1/nat_faq_01"))
        assert r.status_code == 503 and "live model" in r.get_json()["error"]
        assert server.app.test_client().get("/api/genai/status").get_json()["llm"] is False
    finally:
        server._LLM, server._LLM_ERR = old, err




def test_custom_flow_end_to_end(c):
    v1 = "## Pricing\nNimbus Storage costs 20 dollars per month.\n\n## Backup\nNimbus Backup costs 8 dollars per month."
    s = c.post("/api/genai/session", json=dict(custom=dict(v1=v1, v2=v1 + "\n\nSeveral users report that Nimbus Storage costs 25 dollars per month.",
                                                            questions=["What is the cost of Nimbus Storage?", "What is the cost of Nimbus Backup?"]))).get_json()
    assert [a["value"] for a in s["answers"]] == [20.0, 8.0] and s["calibrated"] is False
    r = c.post(f"/api/genai/session/{s['sid']}/revise", json={}).get_json()
    by = {x["qid"]: x for x in r["rows"]}
    assert by["q1"]["new"]["status"] == "needs_review" and by["q2"]["action"] == "retain" and not r["gold_applicable"]
    assert c.post(f"/api/genai/session/{s['sid']}/revise", json={}).status_code == 409


def test_limits_and_bad_input(c):
    assert c.post("/api/genai/session", json=dict(custom=dict(v1="x" * 9000, questions=["q?"]))).status_code == 400
    assert c.post("/api/genai/session", json=dict(custom=dict(v1="text", questions=[]))).status_code == 400
    assert c.post("/api/genai/session", json=dict(preset="../../etc/passwd")).status_code == 404
    assert c.post("/api/genai/session/nope/revise", json={}).status_code == 404


def test_calibration_file_is_picked_up_when_present(tmp_path):
    import json as j
    f = tmp_path / "tau.json"; f.write_text(j.dumps(dict(tau=0.01, alpha=0.05)))
    old = server._LLM; server._LLM = MockLLMClient(fake); server.app.config["GENAI_CALIB"] = str(f)
    try:
        c = server.app.test_client()
        s = c.post("/api/genai/session", json=dict(custom=dict(v1="Nimbus Backup costs 8 dollars per month.", questions=["What is the cost of Nimbus Backup?"]))).get_json()
        assert s["calibrated"] is True and s["tau"] == 0.01
    finally:
        server.app.config.pop("GENAI_CALIB", None); server._LLM = old
