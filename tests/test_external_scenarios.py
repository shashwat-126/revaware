import json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from revaware.scenarios import load_scenarios
from revaware.ingestion.version_store import Corpus
from revaware.evaluation.splits import EvalLedger, check_splits

ROOT = os.path.join(os.path.dirname(__file__), "..")
D = os.path.join(ROOT, "data", "scenarios")


def run(*args, env=None):
    e = {**os.environ, **(env or {})}; e.pop("ANTHROPIC_API_KEY", None) if env is None else None
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_llm_pilot.py"), *args], capture_output=True, text=True, env=e)


def test_external_scenarios_consistent_and_disjoint_from_other_sets():
    ext = load_scenarios(os.path.join(D, "natural_external")); assert len(ext) == 6 and {s.domain for s in ext} == {"warranty", "housing", "telecom"}
    for s in ext:
        c2 = Corpus.from_docs("v2", s.documents["v2"])
        assert all(f["span"] in c2.chunks[f["chunk_id"]].text for f in s.gold_facts["v2"])
        for q in s.queries:
            assert set(q["evidence_new"]) <= set(c2.chunks)
            assert (q["gold_impact"] == "affected") == ((q["old"]["state"], q["old"]["value"]) != (q["new"]["state"], q["new"]["value"]))
    others = [x for d in ("natural", "natural_heldout") for x in load_scenarios(os.path.join(D, d))]
    assert check_splits(others + ext)["ok"]










