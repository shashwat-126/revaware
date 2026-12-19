"""Phase 1 tests: unparsed guard, token provenance, retriever default, claims/UI sync."""
import csv, json, os, re, sys
import pytest
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from revaware.cost import CostMeter, ESTIMATOR_ID, approx_tokens
from revaware.generation.llm_client import LLMResponse, LLMClient, CachedLLMClient
from revaware.impact.impact_analysis import mentions, is_unparsed
from revaware.impact.uncertainty_policy import UncertaintyConfig, classify
from revaware.experiments.context import RunConfig

BASE = dict(evidence_deleted=False, known_value_change=False, rule_changed=False, uncertain_edge=False,
            unexplained=False, gap=False, cited_modified=False, depth=0, n_changed_chunks=1, closure_size=1, unparsed=False)


def test_mentions_is_false_for_unparsed_key_but_flagged_unparsed():
    assert is_unparsed("") and not is_unparsed("A|cost")
    assert mentions("Plan A costs 5 dollars per month.", "") is False


def test_unparsed_guard_routes_to_revalidate_even_without_gap_signal():
    sig = {**BASE, "unparsed": True}
    cfg = UncertaintyConfig(use_gap=False)
    assert classify(sig, cfg)[:2] == ("uncertain", "revalidate")
    assert "unparsed_query_cannot_check_dependencies" in classify(sig, cfg)[2]
    assert classify(sig, UncertaintyConfig(use_gap=False, use_unparsed_guard=False))[1] == "retain"   # pre-Phase-1 behaviour
    assert classify(sig, UncertaintyConfig(use_uncertainty=False))[1] == "retain"                     # 'no uncertain state' ablation keeps its meaning
    assert classify({**BASE, "known_value_change": True, "unparsed": True}, cfg)[1] == "recompute"   # affected still wins




def test_cost_meter_separates_measured_and_estimated():
    m = CostMeter()
    assert m.token_source == "none"
    m.add_generation(100, 10, "measured"); assert m.token_source == "measured"
    m.add_validation(50, 5); assert m.token_source == "mixed"
    d = m.to_dict()
    assert d["measured_input_tokens"] == 100 and d["estimated_input_tokens"] == 50 and d["total_tokens"] == 165
    assert d["estimator_id"] == ESTIMATOR_ID and approx_tokens("a b c") == 4
    with pytest.raises(ValueError): m.add_llm(1, 1, "guess")


def test_usage_source_survives_cache_and_legacy_entries_are_estimated(tmp_path):
    class Inner(LLMClient):
        model = "x"
        def complete(self, s, p, max_tokens=800): return LLMResponse("t", 3, 4, usage_source="measured")
    c = CachedLLMClient(Inner(), str(tmp_path))
    assert c.complete("s", "p").usage_source == "measured"
    assert c.complete("s", "p").cached and c.complete("s", "p").usage_source == "measured"
    for f in tmp_path.iterdir():                       # simulate a pre-Phase-1 cache file
        d = json.load(open(f)); d.pop("src"); json.dump(d, open(f, "w"))
    assert c.complete("s", "p").usage_source == "estimated"


def test_default_retriever_is_bm25_and_holds_at_300_leaves():
    assert RunConfig().retrieval == "bm25"
    from revaware.experiments.scale import make_scaled_scenario
    from revaware.scenarios import Scenario
    from revaware.experiments.baselines import FullRefresh
    from revaware.experiments.run import run_methods
    q, _ = run_methods([Scenario(make_scaled_scenario(300, n_queries=60, seed=0))], [FullRefresh()], RunConfig())
    assert sum(r["correct"] for r in q) / len(q) == 1.0








# ---------------------------------------------------------------- Phase 6: SQLite WAL, concurrency, auth, logging
def test_sqlite_store_wal_roundtrip_and_audit(tmp_path):
    from revaware.engine.sqlite_store import SQLiteStore
    st = SQLiteStore(str(tmp_path / "s.db")); assert st.journal_mode().lower() == "wal"
    st.put_session("a", {"x": 1}); st.put_session("a", {"x": 2}); assert st.get_session("a") == {"x": 2} and st.count_sessions() == 1
    st.append_audit("a", [{"qid": "q1"}, {"qid": "q2"}]); assert [r["qid"] for r in st.audit("a")] == ["q1", "q2"]
    st.delete_session("a"); assert st.get_session("a") is None and st.audit("a") == []


def test_sqlite_store_concurrent_writers_do_not_lose_updates(tmp_path):
    import threading
    from revaware.engine.sqlite_store import SQLiteStore
    st = SQLiteStore(str(tmp_path / "c.db")); errs = []
    def work(i):
        try:
            for j in range(25): st.put_session(f"s{i}", {"n": j}); st.append_audit(f"s{i}", [{"qid": f"{i}-{j}"}]); st.get_session(f"s{i}")
        except Exception as e: errs.append(e)
    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]; [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs and st.count_sessions() == 8 and all(len(st.audit(f"s{i}")) == 25 and st.get_session(f"s{i}") == {"n": 24} for i in range(8))


def test_engine_state_roundtrips_through_sqlite(tmp_path):
    from revaware.engine.update_engine import UpdateEngine
    from revaware.engine.sqlite_store import SQLiteStore
    st = SQLiteStore(str(tmp_path / "e.db")); e = UpdateEngine(store=st, store_key="t")
    docs = {"d": "Alpha Node supports 100 requests per second.\n"}; e.bootstrap("v1", docs, {"q1": "What is the capacity of Alpha Node?"})
    e2 = UpdateEngine(store=st, store_key="t"); assert e2.order == ["v1"] and e2.records["q1"].value == e.records["q1"].value


@pytest.fixture()
def flask_app(monkeypatch, tmp_path):
    pytest.importorskip("flask"); sys.path.insert(0, os.path.join(ROOT, "app")); import server
    from revaware.engine.sqlite_store import SQLiteStore
    monkeypatch.setattr(server, "_STORE", SQLiteStore(str(tmp_path / "app.db"))); monkeypatch.delenv("REVAWARE_LLM", raising=False)
    monkeypatch.setattr(server, "_LLM", None); monkeypatch.setattr(server, "_LLM_ERR", None); server._sessions.clear()
    return server


def test_api_auth_required_when_keys_set(flask_app, monkeypatch):
    c = flask_app.app.test_client()
    assert c.get("/api/scenarios").status_code == 200                                   # no keys configured -> open (demo default)
    monkeypatch.setenv("REVAWARE_API_KEYS", "k1,k2")
    assert c.get("/api/scenarios").status_code == 401 and c.get("/api/scenarios", headers={"X-API-Key": "nope"}).status_code == 401
    assert c.get("/api/scenarios", headers={"X-API-Key": "k2"}).status_code == 200 and c.get("/api/scenarios", headers={"Authorization": "Bearer k1"}).status_code == 200
    assert c.get("/api/health").status_code == 200 and c.get("/").status_code == 200   # health and the static page stay open


def test_session_survives_memory_loss_via_sqlite_and_requests_are_logged(flask_app, caplog):
    import logging
    c = flask_app.app.test_client()
    sid = c.post("/api/session", json=dict(set="natural", scenario_id="nat_faq_01")).get_json()["sid"]
    r = c.post(f"/api/session/{sid}/revise", json={}); assert r.status_code == 200
    flask_app._sessions.clear()                                                         # simulate a restart / eviction
    with caplog.at_level(logging.INFO, logger="revaware.access"):
        a = c.get(f"/api/session/{sid}/audit"); assert a.status_code == 200 and isinstance(a.get_json(), list)
    assert c.post(f"/api/session/{sid}/revise", json={}).status_code == 409             # restored session knows it was already revised
    lines = [json.loads(r.message) for r in caplog.records if r.name == "revaware.access"]
    assert lines and {"method", "path", "status", "ms", "sid"} <= set(lines[0])
