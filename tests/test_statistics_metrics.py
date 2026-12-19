import os, sys, csv, json, math, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from revaware.evaluation.inference import exact_sign_test, paired_permutation_test, holm, paired_effect
from revaware.evaluation.extended_metrics import (macro_by_scenario, unsupported_answer_rate, abstention_quality,
                                                  final_false_retention_rate, extended)
from revaware.evaluation.splits import check_splits, EvalLedger
from revaware.scenarios import load_scenarios, Scenario
from revaware.engine import UpdateEngine, VALID

ROOT = os.path.join(os.path.dirname(__file__), "..")
NAT = os.path.join(ROOT, "data", "scenarios", "natural")


def test_sign_test_known_values_and_min_p():
    assert abs(exact_sign_test([1, 1, 1, 1, 1]) - 2 / 32) < 1e-12            # 5 of 5 -> 0.0625, can never reach 0.05
    assert exact_sign_test([1, -1, 1, -1]) == 1.0 and exact_sign_test([0, 0]) == 1.0
    assert abs(paired_permutation_test([1] * 5, [0] * 5) - 2 / 32) < 1e-12
    assert paired_permutation_test([1] * 20, [0] * 20, n_perm=2000) < 0.01


def test_holm_is_monotone_and_conservative():
    adj = holm({"a": 0.01, "b": 0.02, "c": 0.04, "d": 0.5})
    assert adj["a"] == pytest.approx(0.04) and adj["b"] == pytest.approx(0.06) and adj["c"] == pytest.approx(0.08) and adj["d"] == 0.5
    assert all(adj[k] >= p for k, p in {"a": 0.01, "b": 0.02, "c": 0.04, "d": 0.5}.items())


def test_paired_effect_fields():
    e = paired_effect([0.9, 1.0, 0.8, 1.0, 0.9, 1.0, 0.7, 1.0], [0.5, 0.6, 0.5, 0.7, 0.4, 0.8, 0.3, 0.6])
    assert e["n"] == 8 and e["mean_diff"] > 0 and e["ci_lo"] > 0 and e["p_sign"] == pytest.approx(2 / 256)


def row(sc, correct, outcome="recomputed", gi="affected", fs="value", gs="value", ev=True, action="recompute"):
    return dict(scenario_id=sc, correct=correct, outcome=outcome, gold_impact=gi, final_state=fs, gold_state=gs, evidence_valid=ev, action=action)


def test_extended_metrics_final_vs_decision_false_retention():
    rows = [row("s1", False, "revalidated_retained", action="revalidate"),     # revalidated but still wrong: decision says 'not retained', final says retained+wrong
            row("s1", True, "recomputed"), row("s2", True, "retained", "unaffected", action="retain")]
    assert final_false_retention_rate(rows) == 0.5
    assert extended(rows)["decision_false_retention_rate"] == 0.0
    assert macro_by_scenario(rows, lambda r: r["correct"]) == {"s1": 0.5, "s2": 1.0}
    assert unsupported_answer_rate([row("s", True, ev=False), row("s", True)]) == 0.5
    q = abstention_quality([row("s", True, fs="abstain", gs="abstain"), row("s", False, fs="abstain", gs="value"), row("s", False, fs="value", gs="abstain")])
    assert q["abstain_precision"] == 0.5 and q["abstain_recall"] == 0.5 and q["wrongly_answered_unanswerable"] == 0.5


def test_split_check_detects_leakage_and_bad_labels():
    scs = load_scenarios(NAT)
    assert check_splits(scs)["ok"]
    raw = json.loads(json.dumps(scs[0].raw)); raw["scenario_id"] = "leaky"; raw["split"] = "test" if scs[0].split != "test" else "dev"
    out = check_splits(scs + [Scenario(raw)])
    assert not out["ok"] and any(i.startswith("leakage:") and "leaky" in i for i in out["issues"])
    raw2 = json.loads(json.dumps(scs[0].raw)); raw2["split"] = "banana"
    assert any(i.startswith("bad_split") for i in check_splits([Scenario(raw2)])["issues"])


def test_test_ledger_blocks_second_test_run_but_not_dev(tmp_path):
    led = EvalLedger(str(tmp_path / "l.json"))
    led.guard("test", "sysA"); led.record("test", "sysA", "h1")
    led.guard("dev", "sysA"); led.record("dev", "sysA", "h2"); led.guard("dev", "sysA")          # dev can repeat
    with pytest.raises(PermissionError): led.guard("test", "sysA")
    with pytest.raises(PermissionError): EvalLedger(str(tmp_path / "l.json")).guard("test", "sysA")   # persisted
    led.guard("test", "sysB")                                                                          # new frozen system -> allowed
    led.guard("test", "sysA", force=True); led.record("test", "sysA", "h1", forced=True)
    assert led.entries[-1]["forced"] is True
    led.record("heldout", "sysA", "h3")
    with pytest.raises(PermissionError): EvalLedger(str(tmp_path / "l.json")).guard("heldout", "sysA")   # held-out is guarded like test


def test_engine_handles_a_chain_of_three_versions(tmp_path):
    sc = {s.scenario_id: s for s in load_scenarios(NAT)}["nat_tech_01"]
    v1, v2 = sc.documents["v1"], sc.documents["v2"]
    v3 = dict(v2); v3["gateway_guide"] = v2["gateway_guide"].replace("520 requests", "640 requests")
    eng = UpdateEngine(workdir=str(tmp_path)); eng.bootstrap("v1", v1, {q["qid"]: q["text"] for q in sc.queries})
    assert eng.process_revision("v2", v2).status == "applied" and eng.process_revision("v3", v3).status == "applied"
    atlas = next(q["qid"] for q in sc.queries if q["key"] == "Atlas Gateway|capacity")
    r = eng.records[atlas]
    assert r.value == 640 and r.validity == VALID and [h["value"] for h in r.history] == [400, 520]
    assert all(h["status"] == "superseded" for h in r.history) and eng.order == ["v1", "v2", "v3"]
    assert UpdateEngine(workdir=str(tmp_path)).records[atlas].history == r.history


