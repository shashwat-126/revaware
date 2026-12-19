import json
from revaware.engine.update_engine import DEFAULT_CFG
from revaware.experiments.context import Context, RunConfig
from revaware.experiments.llm_baselines import LLMImpactJudge, UncertaintyAwareLLMVerify, SYSTEM_JUDGE, SYSTEM_VERIFY
from revaware.experiments.run import run_methods
from revaware.generation.llm_client import MockLLMClient
from revaware.scenarios import load_scenarios


def faq():
    return [s for s in load_scenarios("data/scenarios/natural") if s.scenario_id == "nat_faq_01"]


def judge_by_entity(system, prompt):
    # a scripted 'model': affected iff the question's product is named in a changed sentence
    if system == SYSTEM_JUDGE:
        q = prompt.split("Question:")[1].split("\n")[0]
        changed = prompt.split("Changed sentences in the revision:")[1]
        ent = "Nimbus Storage" if "Nimbus Storage" in q else ("Nimbus Backup" if "Nimbus Backup" in q else "")
        return json.dumps({"affected": bool(ent) and ent in changed, "reason": "scripted"})
    if system == SYSTEM_VERIFY:
        return json.dumps({"still_valid": True, "reason": "scripted"})
    raise AssertionError("unexpected prompt")


def run(method):
    q, s = run_methods(faq(), [method], RunConfig(**DEFAULT_CFG))
    return q, s


def test_llm_judge_decides_per_answer_and_charges_tokens():
    m = LLMImpactJudge(MockLLMClient(judge_by_entity))
    q, s = run(m)
    acts = {r["qid"]: r["action"] for r in q}
    assert acts["q2"] == "retain" and acts["q1"] == "recompute"      # Backup untouched, Storage named in the change
    assert s[0]["validation_calls"] == 4 and s[0]["input_tokens"] > 0


def test_llm_judge_fails_safe_on_garbage_and_exceptions():
    bad = LLMImpactJudge(MockLLMClient(lambda s, p: "I think maybe"))
    q, _ = run(bad)
    assert all(r["action"] == "recompute" for r in q) and bad.stats

    def boom(s, p): raise TimeoutError("down")
    q, _ = run(LLMImpactJudge(MockLLMClient(boom)))
    assert all(r["action"] == "recompute" for r in q)


def test_llm_verify_replaces_idealised_judge():
    keep = UncertaintyAwareLLMVerify(MockLLMClient(judge_by_entity))
    q, _ = run(keep)
    mem = [r for r in q if r["qid"] == "q4"][0]                     # the 'uncertain' memory question
    assert mem["action"] == "revalidate" and mem["outcome"] == "revalidated_retained"
    reject = UncertaintyAwareLLMVerify(MockLLMClient(lambda s, p: json.dumps({"still_valid": False})))
    q, _ = run(reject)
    assert [r for r in q if r["qid"] == "q4"][0]["outcome"] == "revalidated_recomputed"
    broken = UncertaintyAwareLLMVerify(MockLLMClient(lambda s, p: "nonsense"))
    q, _ = run(broken)
    assert [r for r in q if r["qid"] == "q4"][0]["outcome"] == "revalidated_recomputed"      # failed check never retains


def test_context_wires_llm_client_into_hybrid_extractor():
    from revaware.generation.mock_model import SimulatedModel
    sc = faq()[0]
    ctx = Context(sc, RunConfig(reader_level="hybrid", graph_level="hybrid"), MockLLMClient(SimulatedModel()))
    assert ctx.ex_read.level == "hybrid" and ctx.ex_graph.llm is not None


