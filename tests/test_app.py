"""Smoke/behaviour tests for the demo server (Flask test client; no network, no browser)."""
import os, sys
import pytest

pytest.importorskip("flask")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
import server  # noqa: E402


@pytest.fixture()
def c(monkeypatch):
    """Always the offline engine, whatever the shell has exported (REVAWARE_LLM / GROQ_API_KEY)."""
    monkeypatch.delenv("REVAWARE_LLM", raising=False)
    monkeypatch.setattr(server, "_LLM", None); monkeypatch.setattr(server, "_LLM_ERR", None)
    return server.app.test_client()


def _start(c, sid="nat_faq_01"):
    r = c.post("/api/session", json=dict(set="natural", scenario_id=sid))
    assert r.status_code == 200
    return r.get_json()


def test_catalog_lists_sets(c):
    cat = c.get("/api/scenarios").get_json()
    assert any(x["set"] == "natural" and len(x["scenarios"]) >= 10 for x in cat)


def test_conflict_scenario_never_keeps_stale_value_as_valid(c):
    s = _start(c)
    r = c.post(f"/api/session/{s['sid']}/revise", json={}).get_json()
    by = {x["qid"]: x for x in r["rows"]}
    # q1: the new community post conflicts with the official price -> must not still say 20 as "valid"
    assert by["q1"]["new"]["state"] == "abstain" and by["q1"]["final_status"] != "valid"
    # q2: untouched fact is retained
    assert by["q2"]["action_taken"] == "retain" and by["q2"]["new"]["value"] == 8.0
    assert r["gold_applicable"] and r["metrics"]["correct_engine"] >= r["metrics"]["correct_no_update"]


def test_editing_v2_switches_gold_off(c):
    s = _start(c)
    v2 = {k: v["v2"].replace("25 dollars", "30 dollars") for k, v in s["docs"].items()}
    r = c.post(f"/api/session/{s['sid']}/revise", json=dict(v2=v2)).get_json()
    assert r["edited"] and not r["gold_applicable"] and all("gold" not in x for x in r["rows"])


def test_bad_input_is_rejected_and_state_untouched(c):
    s = _start(c)
    r = c.post(f"/api/session/{s['sid']}/revise", json=dict(v2={"faq": "   "}))
    assert r.status_code == 400
    ok = c.post(f"/api/session/{s['sid']}/revise", json={})        # the session is still usable
    assert ok.status_code == 200


def test_second_revision_and_late_questions_refused(c):
    s = _start(c)
    assert c.post(f"/api/session/{s['sid']}/revise", json={}).status_code == 200
    assert c.post(f"/api/session/{s['sid']}/revise", json={}).status_code == 409
    assert c.post(f"/api/session/{s['sid']}/ask", json=dict(text="What is the cost of Nimbus Backup?")).status_code == 409


def test_unknown_session_and_scenario(c):
    assert c.post("/api/session/nope/revise", json={}).status_code == 404
    assert c.post("/api/session", json=dict(set="natural", scenario_id="zzz")).status_code == 404


def test_unparseable_question_abstains(c):
    s = _start(c)
    a = c.post(f"/api/session/{s['sid']}/ask", json=dict(text="tell me a joke")).get_json()["answer"]
    assert a["state"] == "abstain"


def test_custom_flow_and_review_resolution(c):
    v1 = "Alpha Service costs 10 dollars per month.\n\nBeta Service costs 5 dollars per month.\n\nThe total cost of Bundle Pack is the sum of the cost of Alpha Service and Beta Service."
    v2 = v1.replace("10 dollars", "12 dollars")
    s = c.post("/api/session", json=dict(custom=dict(v1=v1, v2=v2, questions=["What is the cost of Bundle Pack?", "What is the cost of Beta Service?"]))).get_json()
    assert [a["value"] for a in s["answers"]] == [15.0, 5.0]
    r = c.post(f"/api/session/{s['sid']}/revise", json={}).get_json()
    by = {x["qid"]: x for x in r["rows"]}
    assert by["q1"]["new"]["value"] == 17.0 and by["q2"]["action_taken"] == "retain" and not r["gold_applicable"]
    assert r["graph"]["edges"]


def test_evalset_runs_and_engine_not_worse_than_no_update(c):
    r = c.get("/api/evalset?set=natural").get_json()
    assert not [x for x in r["rows"] if x.get("error")]
    assert r["totals"]["us"] >= r["totals"]["no"]


def test_extraction_view_flags_unreadable_numbers_and_reads_thousands(c):
    doc = "Atlas Cache costs ten dollars per month.\n\nAtlas Cache requires 512 megabytes of memory.\n\nBeta Store costs 1,200 dollars per month."
    s = c.post("/api/session", json=dict(custom=dict(v1=doc, v2="", questions=["What is the cost of Beta Store?", "What is the cost of Atlas Cache?"]))).get_json()
    assert [a["value"] for a in s["answers"]] == [1200.0, None]            # 1,200 is not truncated; number word abstains
    ex = s["extraction"]["v1"]
    assert {f["value"] for f in ex["facts"]} == {512.0, 1200.0}
    assert any("ten dollars" in u for u in ex["unparsed"])


def test_provenance_is_reported_from_data(c):
    cat = {x["set"]: x for x in c.get("/api/scenarios").get_json()}
    assert cat["natural_heldout"]["provenance"]["any_adjudicated"] is False
    assert cat["natural_heldout"]["provenance"]["annotators"]
