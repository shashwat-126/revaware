import os, sys, json, csv, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from revaware.scenarios import load_scenarios
from revaware.ingestion.version_store import Corpus
from revaware.evaluation.agreement import cohen_kappa, percent_agreement, edge_agreement
from revaware.evaluation.retrieval_metrics import recall_at_k, mrr, ndcg_at_k, precision_at_k
from revaware.experiments.context import RunConfig
from revaware.experiments.baselines import standard_methods
from revaware.experiments.run import run_methods

NAT = os.path.join(os.path.dirname(__file__), "..", "data", "scenarios", "natural")


def test_natural_scenarios_are_consistent():
    scs = load_scenarios(NAT)
    assert len(scs) == 10 and {s.annotation["status"] for s in scs} == {"author_drafted_unreviewed"}
    for s in scs:
        c2 = Corpus.from_docs("v2", s.documents["v2"])
        for f in s.gold_facts["v2"]:                       # every gold fact span occurs verbatim in its chunk
            assert f["span"] in c2.chunks[f["chunk_id"]].text
        for q in s.queries:
            assert set(q["evidence_new"]) <= set(c2.chunks)
            changed = (q["old"]["state"], q["old"]["value"]) != (q["new"]["state"], q["new"]["value"])
            assert (q["gold_impact"] == "affected") == changed


def test_splits_are_disjoint_by_scenario():
    sp = {}
    for s in load_scenarios(NAT): sp.setdefault(s.split, []).append(s.scenario_id)
    assert set(sp) == {"dev", "val", "test"} and sum(map(len, sp.values())) == len({i for v in sp.values() for i in v})


def test_unparsed_question_does_not_crash():
    scs = [s for s in load_scenarios(NAT) if s.scenario_id == "nat_tech_01"]
    q, _ = run_methods(scs, standard_methods(), RunConfig())
    assert {r["method"] for r in q} >= {"UncertaintyAware", "FullRefresh"}
    unparsed = [r for r in q if r["method"] == "UncertaintyAware" and r["final_state"] == "abstain" and r["gold_state"] == "value"]
    assert unparsed                                          # free-wording questions are abstained, not crashed on


def test_agreement_metrics():
    a = ["affected", "affected", "unaffected", "unaffected"]; b = ["affected", "unaffected", "unaffected", "unaffected"]
    assert percent_agreement(a, b) == 0.75 and abs(cohen_kappa(a, b) - 0.5) < 1e-9 and cohen_kappa(a, a) == 1.0
    e = edge_agreement({("a", "b"), ("c", "d")}, {("a", "b"), ("x", "y")})
    assert e["precision"] == 0.5 and e["recall"] == 0.5 and abs(e["jaccard"] - 1 / 3) < 1e-9


def test_retrieval_metrics():
    ranked = ["x", "g1", "y", "g2"]; gold = ["g1", "g2"]
    assert recall_at_k(ranked, gold, 2) == 0.5 and precision_at_k(ranked, gold, 4) == 0.5 and mrr(ranked, gold) == 0.5
    assert 0 < ndcg_at_k(ranked, gold, 4) < 1 and ndcg_at_k(["g1", "g2"], gold, 2) == 1.0


