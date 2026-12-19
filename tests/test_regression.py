"""Locks the pilot results from the original run (outputs/pilot_run) so refactors cannot silently change them."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from revaware.scenarios import load_scenarios
from revaware.experiments.run import run_methods, aggregate
from revaware.experiments.baselines import standard_methods
from revaware.experiments.context import RunConfig

PILOT = os.path.join(os.path.dirname(__file__), "..", "data", "scenarios", "pilot")


def test_pilot_exp1_matches_original_run():
    scs = load_scenarios(PILOT)
    q, s = run_methods(scs, standard_methods(), RunConfig())
    by = {m: aggregate([r for r in q if r["method"] == m], [r for r in s if r["method"] == m]) for m in
          {r["method"] for r in q}}
    exp = {"FullRefresh": 1.0, "UncertaintyAware": 1.0, "OracleImpactSet": 1.0, "NoUpdate": 0.847,
           "CurrentSelective": 0.897, "ProvenanceOnly": 0.890}
    for m, v in exp.items():
        assert abs(by[m]["answer_correctness"] - v) < 0.002, (m, by[m]["answer_correctness"], v)
    assert by["UncertaintyAware"]["false_retention_rate"] == 0.0
    assert by["UncertaintyAware"]["total_tokens"] < 0.5 * by["FullRefresh"]["total_tokens"] * 1.0 + 1
