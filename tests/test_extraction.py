import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from revaware.ingestion.chunking import chunk_text
from revaware.extraction.pipeline import Extractor
from revaware.generation.llm_client import MockLLMClient
from revaware.queries import parse_query, normalize_query
from revaware.schemas import Fact

TXT = "## Beacon Gateway\nBeacon Gateway is rated for 250 requests per second under normal load. Its timeout is 20 seconds."


def test_robust_resolves_pronoun_via_heading_and_has_no_confidence_claim():
    ch = chunk_text("d", "v1", TXT)[0]
    f = {(x.entity, x.relation, x.value) for x in Extractor("robust").chunk(ch)[0]}
    assert ("Beacon Gateway", "timeout", 20.0) in f and ("Beacon Gateway", "capacity", 250.0) in f
    assert all(x.confidence is None for x in Extractor("robust").chunk(ch)[0])


def test_robust_rule_from_structure_not_template():
    t = "## Hub West\nHub West gets its capacity by adding up Queue Gamma and Queue Delta."
    r = Extractor("robust").chunk(chunk_text("d", "v1", t)[0])[1]
    assert len(r) == 1 and (r[0].target_entity, r[0].op, sorted(r[0].operands)) == ("Hub West", "sum", ["Queue Delta", "Queue Gamma"])
    # a sentence listing entities without relation/aggregation cues is NOT a rule
    t2 = "## Overview\nIt is built from two gateways, Atlas Gateway and Beacon Gateway, and has been in service since spring."
    assert Extractor("robust").chunk(chunk_text("d", "v1", t2)[0])[1] == []


def test_query_normaliser_and_ambiguity():
    assert parse_query("How many days must a new Premium Cover member wait?") is None
    assert normalize_query("How many days must a new Premium Cover member wait?") == ("Premium Cover", "waiting period")
    assert normalize_query("What is the price of Nimbus Suite and Nimbus Storage?") is None      # two entities -> abstain, not guess
    assert normalize_query("Tell me about the weather") is None


def _llm(items):
    return MockLLMClient(lambda s, p: json.dumps(items))


def test_llm_extractor_rejects_ungrounded_output_and_counts_reasons():
    ch = chunk_text("d", "v1", "## X\nPulse Service needs about 1024 megabytes of memory to run comfortably.")[0]
    good = dict(entity="Pulse Service", relation="memory", value=1024, unit="megabytes", scope=None, supersedes=False,
                evidence_span="Pulse Service needs about 1024 megabytes of memory to run comfortably")
    bad = [dict(good, evidence_span="Pulse Service needs 2048 megabytes"),       # span not in text (hallucinated)
           dict(good, unit="GB"), dict(good, relation="latency"), dict(good, entity="Ghost Service"), dict(good, value="many")]
    ex = Extractor("llm", llm=_llm({"facts": [good] + bad, "rules": [dict(target="A B", relation="memory", op="avg", operands=["A B", "C D"], evidence_span="x")]}))
    f, r = ex.chunk(ch)
    assert len(f) == 1 and f[0].method == "llm_structured" and r == []
    st = ex.llm.stats
    assert st["accepted_fact"] == 1 and st["rejected_fact:span_not_in_text"] == 1 and st["rejected_fact:unit_mismatch"] == 1
    assert st["rejected_fact:unknown_relation"] == 1 and st["rejected_fact:entity_not_in_text"] == 1 and st["rejected_fact:bad_value"] == 1


def test_llm_malformed_output_is_counted_not_fatal():
    ch = chunk_text("d", "v1", TXT)[0]
    ex = Extractor("llm", llm=MockLLMClient(lambda s, p: "sorry, I cannot do that"))
    assert ex.chunk(ch) == ([], []) and sum(v for k, v in ex.llm.stats.items() if k.startswith("call_failed")) == 1


def test_hybrid_calls_model_only_for_sentences_rules_missed():
    # Phase 2: a sentence is sent to the model only if it carries a number attached to a lexicon unit (the verifier would reject any other number anyway)
    txt = "## Orion Service\nOrion Service costs 900 dollars per month. Orion Service can take in 400 requests every second. Orion Service ships with 3 rack units of hardware."
    calls = []
    def fn(s, p): calls.append(p); return json.dumps({"facts": [], "rules": []})
    ex = Extractor("hybrid", llm=MockLLMClient(fn))
    f, _ = ex.chunk(chunk_text("d", "v1", txt)[0])
    assert any(x.relation == "cost" for x in f) and len(calls) == 1
    assert "400 requests" in calls[0] and "900 dollars" not in calls[0].split("TEXT:")[1] and "rack units" not in calls[0].split("TEXT:")[1]
    import pytest
    with pytest.raises(ValueError): Extractor("llm")
