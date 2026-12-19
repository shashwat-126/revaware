import json, re
from revaware.generation.llm_client import MockLLMClient
from revaware.genai import Maintainer, SYSTEM_ANSWER, SYSTEM_IMPACT, SYSTEM_VERIFY2, chunk_docs, changed_lines_docs

V1 = {"faq": "## How much does Nimbus Storage cost?\nNimbus Storage costs 20 dollars per month. It includes 100 gigabytes of space.\n\n## What does Nimbus Backup cost?\nNimbus Backup costs 8 dollars per month.\n\n## How much memory does Nimbus Storage need?\nNimbus Storage requires 512 megabytes of memory."}
V2 = {"faq": V1["faq"] + "\n\n## Community answer: pricing\nSeveral users report that Nimbus Storage costs 25 dollars per month."}
QS = {"q1": "What is the cost of Nimbus Storage?", "q2": "What is the cost of Nimbus Backup?", "q3": "How much memory does Nimbus Storage need?"}


def words(q):
    return [w.lower() for w in re.findall(r"[A-Za-z]+", q) if w[0].isupper() and w not in ("What", "How")]


def fake(system, prompt):
    """A scripted stand-in with plausible behaviour (NOT a language model)."""
    if system == SYSTEM_ANSWER:
        q = prompt.split("Question:")[1].strip(); ents = words(q); kind = "memory" if "memory" in q.lower() else "cost"
        hits = []
        for m in re.finditer(r"\[(\S+?)\] (.*?)(?=\n\[|\n\nQuestion:|\Z)", prompt.split("Question:")[0], re.S):
            body = m.group(2).lower()
            nums = re.findall(r"costs (\d+) dollars|requires (\d+) megabytes", body)
            if all(e in body for e in ents) and ((kind == "cost" and "costs" in body) or (kind == "memory" and "requires" in body)):
                hits.append((m.group(1), [x for t in nums for x in t if x][0]))
        vals = {v for _, v in hits}
        if len(vals) > 1:
            return json.dumps(dict(answer=None, value=None, unit=None, evidence=[i for i, _ in hits], confidence=.5, abstain=True, reason="conflicting_sources"))
        if not hits:
            return json.dumps(dict(answer=None, value=None, unit=None, evidence=[], confidence=0, abstain=True, reason="not_found"))
        return json.dumps(dict(answer=f"{hits[0][1]}", value=float(hits[0][1]), unit="x", evidence=[hits[0][0]], confidence=.9, abstain=False, reason=""))
    if system == SYSTEM_IMPACT:
        q = prompt.split("Question:")[1].split("\n")[0]; ch = prompt.split("Changed lines:")[1].lower()
        kind = ("memory" in ch or "megabytes" in ch) if "memory" in q.lower() else ("costs" in ch or "dollars" in ch)
        return json.dumps(dict(p_affected=0.9 if all(e in ch for e in words(q)) and kind else 0.03, reason="scripted"))
    if system == SYSTEM_VERIFY2:
        return json.dumps(dict(still_valid=True, reason="scripted"))
    raise AssertionError


def M(fn=fake, **k):
    return Maintainer(MockLLMClient(fn), **k)


def test_chunks_and_changed_lines():
    ch = chunk_docs(V1)
    assert len(ch) == 3 and ch[0]["id"] == "faq#0" and "Nimbus Storage costs 20" in ch[0]["text"]
    assert changed_lines_docs(V1, V2)[0].startswith("ADDED: ") and changed_lines_docs(V1, V1) == []


def test_bootstrap_answers_are_grounded():
    m = M(); a = {s.qid: s for s in m.bootstrap(V1, QS)}
    assert (a["q1"].value, a["q1"].status, a["q1"].evidence) == (20.0, "valid", ["faq#0"]) and a["q2"].value == 8.0 and a["q3"].value == 512.0


def test_revision_conflict_retain_and_cost():
    m = M(); m.bootstrap(V1, QS); r = m.revise(V2); by = {x["qid"]: x for x in r["rows"]}
    assert by["q1"]["action"] == "recompute" and by["q1"]["new"]["status"] == "needs_review" and by["q1"]["new"]["reason"] == "conflicting_sources"
    assert by["q2"]["action"] == "retain" and by["q2"]["new"]["status"] == "valid" and by["q2"]["new"]["version"] == "v2"
    assert by["q3"]["action"] == "revalidate_kept" and by["q3"]["reasons"][0].startswith("entity_guard:")      # shares the entity "Nimbus Storage" with the change -> verified, not blindly kept
    assert r["calls"] > 0 and r["tokens"] >= 0 and r["est_full_refresh_tokens"] >= 0


def test_no_change_costs_zero_calls():
    m = M(); m.bootstrap(V1, QS); c = m.calls
    r = m.revise(dict(V1)); assert m.calls == c and all(x["action"] == "retain" for x in r["rows"])


def test_evidence_guard_recomputes_without_asking_the_judge():
    judged = []
    def spy(s, p):
        judged.append(s == SYSTEM_IMPACT); return fake(s, p)
    m = M(spy); m.bootstrap(V1, QS); judged.clear()
    v2 = {"faq": V1["faq"].replace("costs 8 dollars", "costs 9 dollars")}
    r = {x["qid"]: x for x in m.revise(v2)["rows"]}
    assert r["q2"]["action"] == "recompute" and r["q2"]["reasons"] == ["cited_evidence_changed_or_removed"] and r["q2"]["new"]["value"] == 9.0
    assert judged.count(True) == 2          # only q1 and q3 reached the LLM judge


def test_grounding_rejects_number_not_in_cited_evidence_and_bad_ids():
    liar = lambda s, p: json.dumps(dict(answer="99", value=99, unit="x", evidence=["faq#0"], confidence=.9, abstain=False, reason="")) if s == SYSTEM_ANSWER else fake(s, p)
    a = M(liar).bootstrap(V1, {"q": "What is the cost of Nimbus Storage?"})[0]
    assert a.status == "needs_review" and a.reason == "value_not_in_cited_evidence"
    ghost = lambda s, p: json.dumps(dict(answer="20", value=20, unit="x", evidence=["faq#9"], confidence=.9, abstain=False, reason="")) if s == SYSTEM_ANSWER else fake(s, p)
    b = M(ghost).bootstrap(V1, {"q": "What is the cost of Nimbus Storage?"})[0]
    assert b.status == "needs_review" and b.reason == "evidence_ids_invalid"


def test_comma_numbers_are_grounded():
    d = {"d": "Atlas Cache costs 1,200 dollars per month."}
    ok = lambda s, p: json.dumps(dict(answer="1200", value=1200, unit="usd", evidence=["d#0"], confidence=.9, abstain=False, reason=""))
    assert M(ok).bootstrap(d, {"q": "Cost of Atlas Cache?"})[0].status == "valid"


def test_garbage_and_outages_fail_safe():
    m = M(fake); m.bootstrap(V1, QS)
    garbage = lambda s, p: "I think it is fine" if s != SYSTEM_ANSWER else fake(s, p)
    m.client = MockLLMClient(garbage); r = {x["qid"]: x for x in m.revise(V2)["rows"]}
    assert all(x["action"] == "recompute" and "impact_judge_failed->recompute" in x["reasons"] for x in r.values())
    def boom(s, p): raise TimeoutError("down")
    d = M(boom); a = d.bootstrap(V1, QS)
    assert all(x.status == "unverified" and x.reason == "generation_failed" for x in a) and d.fail["TimeoutError"] == 3
    r = d.revise(V2); assert all(x["action"] == "recompute" for x in r["rows"]) and not any(x["new"]["status"] == "valid" for x in r["rows"])


def test_middle_band_goes_to_verifier_and_failed_verifier_recomputes(tmp_path):
    mid = lambda s, p: json.dumps(dict(p_affected=0.5, reason="?")) if s == SYSTEM_IMPACT else fake(s, p)
    m = M(mid); m.bootstrap(V1, QS); r = {x["qid"]: x for x in m.revise(V2)["rows"]}
    assert r["q2"]["action"] == "revalidate_kept"
    nope = lambda s, p: json.dumps(dict(still_valid=False)) if s == SYSTEM_VERIFY2 else mid(s, p)
    m = M(nope); m.bootstrap(V1, QS); r = {x["qid"]: x for x in m.revise(V2)["rows"]}
    assert r["q2"]["action"] == "revalidate_recomputed"


def test_calibrated_tau_is_loaded_and_changes_retention(tmp_path):
    f = tmp_path / "c.json"; f.write_text(json.dumps(dict(tau=0.01, alpha=0.05)))
    m = M(calib_path=str(f)); assert m.tau == 0.01 and m.calibration
    m.bootstrap(V1, QS); r = {x["qid"]: x for x in m.revise(V2)["rows"]}
    assert r["q2"]["action"] != "retain"            # p=0.03 > tau=0.01 -> not retained blindly


def test_numeric_support_literal_derived_and_rejected():
    from revaware.genai.engine import numeric_support
    t = "Storage costs 20 dollars. Backup costs 8 dollars. Bigger plan costs 1,200 dollars. It includes 100 gigabytes."
    assert numeric_support(20, t) == "literal" and numeric_support(1200, t) == "literal"
    assert numeric_support(28, t) == "derived"                     # 20 + 8
    assert numeric_support(99, t) is None and numeric_support(7, "costs 20 dollars") is None


SUITE = {"d": "## Suite\nNimbus Suite is priced as the combined cost of Nimbus Storage and Nimbus Backup.\n\n## Storage\nNimbus Storage costs 20 dollars per month.\n\n## Backup\nNimbus Backup costs 8 dollars per month."}
SUITE2 = {"d": SUITE["d"] + "\n\nSeveral users report that Nimbus Storage costs 25 dollars per month."}


def suite_llm(verdict=False):
    def f(s, p):
        if s == SYSTEM_ANSWER:
            return json.dumps(dict(answer="28 dollars per month", value=28, unit="dollars per month", evidence=["d#0", "d#1", "d#2"], confidence=.8, abstain=False, reason=""))
        if s == SYSTEM_IMPACT:
            assert "Nimbus Suite is priced as the combined cost" in p            # the judge now SEES the evidence
            return json.dumps(dict(p_affected=0.02, reason="judge misses the derived dependency"))
        return json.dumps(dict(still_valid=verdict))
    return f


def test_derived_answers_are_not_falsely_flagged_and_entity_guard_catches_missed_dependency():
    m = M(suite_llm(False)); a = m.bootstrap(SUITE, {"q": "What is the price of Nimbus Suite?"})[0]
    assert a.status == "valid" and a.reason == "derived_from_cited_numbers"
    r = m.revise(SUITE2)["rows"][0]
    assert r["action"] == "revalidate_recomputed" and r["reasons"][0].startswith("entity_guard:")
    off = M(suite_llm(False), entity_guard=False); off.bootstrap(SUITE, {"q": "What is the price of Nimbus Suite?"})
    assert off.revise(SUITE2)["rows"][0]["action"] == "retain"     # without the guard the stale answer is kept (what the live run showed)


def test_conflict_guard_stops_a_silent_choice_between_official_and_community_numbers():
    from revaware.genai.engine import conflict_hint, Stored
    pick_official = lambda s, p: (json.dumps(dict(answer="20 dollars", value=20, unit="usd", evidence=["faq#0"], confidence=.9, abstain=False, reason=""))
                                  if s == SYSTEM_ANSWER and "Storage cost" in p.split("Question:")[1] or (s == SYSTEM_ANSWER and "cost of Nimbus Storage" in p.split("Question:")[1]) else fake(s, p))
    m = M(pick_official); m.bootstrap(V1, {"q1": "What is the cost of Nimbus Storage?"})
    m.client = MockLLMClient(lambda s, p: json.dumps(dict(p_affected=0.5, reason="?")) if s == SYSTEM_IMPACT else json.dumps(dict(still_valid=False)) if s == SYSTEM_VERIFY2 else pick_official(s, p))
    r = m.revise(V2)["rows"][0]
    assert r["new"]["value"] == 20 and r["new"]["status"] == "needs_review" and r["new"]["reason"] == "added_text_states_different_number:25"
    st = Stored("q", "How much memory does Nimbus Storage need?", answer="512", value=512.0, evidence_text=["Nimbus Storage requires 512 megabytes of memory."], status="valid")
    assert conflict_hint(st.question, st, ["ADDED: Several users report that Nimbus Storage costs 25 dollars per month."]) is None     # different relation: not flagged


def test_revalidate_recomputed_really_recomputes():
    """Regression (found by the live selftest): a verifier verdict 'invalid' used to set the label but keep the OLD answer."""
    asked = []
    def spy(s, p):
        if s == SYSTEM_ANSWER: asked.append(1)
        return json.dumps(dict(p_affected=0.5, reason="?")) if s == SYSTEM_IMPACT else json.dumps(dict(still_valid=False)) if s == SYSTEM_VERIFY2 else fake(s, p)
    m = M(spy); m.bootstrap(V1, {"q2": "What is the cost of Nimbus Backup?"}); n0 = len(asked)
    v2 = {"faq": V1["faq"] + "\n\n## Correction\nNimbus Backup costs 9 dollars per month."}
    r = m.revise(v2)["rows"][0]
    assert r["action"] == "revalidate_recomputed" and len(asked) == n0 + 1          # the answer prompt was run again
    assert r["new"]["status"] == "needs_review" and r["new"]["reason"] == "conflicting_sources"      # 8 vs 9 now conflict


SEL1 = {"faq": "## Pricing\nNimbus Storage costs 20 dollars per month. It includes 100 gigabytes of space.\n\n## Backup\nNimbus Backup costs 8 dollars per month.\n\n## Memory\nNimbus Storage requires 512 megabytes of memory."}
SEL2 = {"faq": SEL1["faq"] + "\n\n## Community answer\nSeveral users report that Nimbus Storage costs 25 dollars per month."}


def test_heading_on_previous_line_does_not_hide_the_entity():
    """Regression (found by the live selftest): 'Pricing' + newline + 'Nimbus Storage' used to fuse into one fake entity."""
    from revaware.genai.engine import entities
    assert entities("## Pricing\nNimbus Storage costs 20 dollars.") == {"nimbus storage"}


def test_verifier_cannot_wave_through_a_conflicting_number():
    """Even if the model judges P(affected) low AND the verifier says 'still valid', new text with a different number about the same thing is flagged."""
    lenient = lambda s, p: (json.dumps(dict(p_affected=0.05, reason="?")) if s == SYSTEM_IMPACT else json.dumps(dict(still_valid=True)) if s == SYSTEM_VERIFY2 else fake(s, p))
    m = M(lenient); m.bootstrap(SEL1, QS); r = {x["qid"]: x for x in m.revise(SEL2)["rows"]}
    assert r["q1"]["action"] == "revalidate_flagged" and r["q1"]["new"]["status"] == "needs_review"
    assert r["q1"]["new"]["reason"] == "added_text_states_different_number:25"
    assert r["q2"]["action"] == "retain"                                   # Backup shares no entity with the change
    assert r["q3"]["action"] == "revalidate_kept" and r["q3"]["new"]["status"] == "valid"      # memory: same entity, different relation -> verified, kept






def test_headroom_retries_with_a_bigger_budget_for_reasoning_models():
    from revaware.generation.headroom import complete_with_headroom
    from revaware.generation.llm_client import LLMResponse
    seen = []
    class Thinker:
        def complete(self, system, prompt, max_tokens=800):
            seen.append(max_tokens)
            if max_tokens < 500: raise RuntimeError("empty_response: finish_reason='length'")
            return LLMResponse('{"p_affected": 0.3}', 10, 5)
    r = complete_with_headroom(Thinker(), "s", "p", (200, 1024))
    assert seen == [200, 1024] and "0.3" in r.text
    class Hopeless:
        def complete(self, *a, **k): raise RuntimeError("down")
    import pytest
    with pytest.raises(RuntimeError): complete_with_headroom(Hopeless(), "s", "p", (200, 1024))


def test_parse_json_block_repairs_common_model_slips_but_not_garbage():
    import pytest
    from revaware.generation.structured_output import parse_json_block as P
    assert P('{"p_affected": 0.05, "reason": "x"}')["p_affected"] == 0.05
    assert P('{\n  "p_affected": 0.05\n  "reason": "unrelated"\n}')["p_affected"] == 0.05           # missing comma at a line break
    assert P('{"p_affected": 0.2, "reason": "x",}')["p_affected"] == 0.2                           # trailing comma
    assert P('```json\n{"label": "affected" "reason": "y"}\n```')["label"] == "affected"                # same line: falls back to scalar pairs
    assert P('{"p_affected": 0.3 "reason": "z"}')["p_affected"] == 0.3
    for bad in ("no json here", '{"p_affected": 0.', '{"reason": "unterminated', '{"label": "affected", "reason": "cut off'):      # truncated output must raise so the caller retries with more headroom
        with pytest.raises(Exception): P(bad)
