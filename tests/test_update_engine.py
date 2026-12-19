import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from revaware.scenarios import load_scenarios
from revaware.engine import UpdateEngine, VALID, UNVERIFIED, NEEDS_REVIEW, ABSTAINED
from revaware.engine.audit import final_status
from revaware.experiments.context import Context
from revaware.schemas import AnswerRecord, Citation
from revaware.ingestion.version_store import Corpus

NAT = os.path.join(os.path.dirname(__file__), "..", "data", "scenarios", "natural")
SC = {s.scenario_id: s for s in load_scenarios(NAT)}


def boot(sid, tmp=None):
    s = SC[sid]
    eng = UpdateEngine(workdir=str(tmp) if tmp else None)
    eng.bootstrap("v1", s.documents["v1"], {q["qid"]: q["text"] for q in s.queries})
    return eng, s


def test_revision_updates_answers_keeps_history_and_audits(tmp_path):
    eng, s = boot("nat_policy_03", tmp_path)
    rep = eng.process_revision("v2", s.documents["v2"])
    assert rep.status == "applied" and eng.current == "v2"
    fam = next(q["qid"] for q in s.queries if q["key"] == "Family Bundle|claim limit")
    r = eng.records[fam]
    # Known limitation, asserted on purpose: the join arrives only as a possible dependency, the deterministic judge cannot
    # resolve it (gold is 11000), so the engine must NOT call 9000 valid.
    assert r.value == 9000 and r.validity == NEEDS_REVIEW
    a = next(x for x in rep.audit if x.qid == fam)
    assert a.impact == "uncertain" and a.action_taken == "revalidate_retained" and a.validation["why"] == "unresolved_possible_dependency"
    stu = next(q["qid"] for q in s.queries if q["key"] == "Student Plan|claim limit")
    assert eng.records[stu].value == 2000 and eng.records[stu].validity == VALID
    assert eng.records[stu].history[-1]["status"] == "superseded"           # abstain (v1) -> 2000 (v2), old answer kept
    q = {x["qid"]: x for x in eng.review_queue()}
    assert fam in q and q[fam]["why"] == "unresolved_possible_dependency" and stu not in q
    r2 = eng.resolve_review(fam, accept=True, value=11000, note="join sentence read by reviewer")
    assert r2.value == 11000 and r2.validity == VALID and r2.history[-1]["resolved_by"] == "human" and fam not in {x["qid"] for x in eng.review_queue()}
    assert UpdateEngine(workdir=str(tmp_path)).records[fam].value == 11000   # human decision persisted
    assert {x.qid for x in rep.audit} == set(eng.records) and all(x.from_version == "v1" and x.to_version == "v2" for x in rep.audit)


def test_unaffected_answers_are_retained_with_validated_evidence():
    eng, s = boot("nat_faq_02")
    rep = eng.process_revision("v2", s.documents["v2"])
    assert all(a.action_taken in ("retain", "revalidate_retained") for a in rep.audit)
    assert all(a.validation.get("ok") for a in rep.audit if a.new.get("state") == "value")


@pytest.mark.parametrize("bad", [{}, None, {"a": ""}, {"a": "   \n"}, {"a": "x\x00y"}, {"a": 5}, {"": "text"}])
def test_invalid_revisions_are_rejected_and_state_untouched(bad, tmp_path):
    eng, s = boot("nat_tech_01", tmp_path)
    before = json.dumps({q: r.to_dict() for q, r in eng.records.items()}, sort_keys=True)
    rep = eng.process_revision("v2", bad)
    assert rep.status == "rejected" and eng.current == "v1"
    assert json.dumps({q: r.to_dict() for q, r in eng.records.items()}, sort_keys=True) == before


def test_idempotent_and_immutable_versions():
    eng, s = boot("nat_tech_01")
    assert eng.process_revision("v2", s.documents["v2"]).status == "applied"
    snap = json.dumps({q: r.to_dict() for q, r in eng.records.items()}, sort_keys=True)
    assert eng.process_revision("v2", s.documents["v2"]).status == "no_change"          # same id + content
    assert eng.process_revision("v2", {"x": "## T\nDifferent."}).status == "rejected"   # same id, different content
    assert eng.process_revision("v3", s.documents["v2"]).status == "no_change"          # same content as current
    assert json.dumps({q: r.to_dict() for q, r in eng.records.items()}, sort_keys=True) == snap and eng.order == ["v1", "v2"]


def test_pipeline_failure_marks_everything_unverified_and_recovers(tmp_path, monkeypatch):
    eng, s = boot("nat_tech_01", tmp_path)
    import revaware.engine.update_engine as ue
    real = ue.Context
    def boom(*a, **k): raise RuntimeError("extractor crashed")
    monkeypatch.setattr(ue, "Context", boom)
    rep = eng.process_revision("v2", s.documents["v2"])
    assert rep.status == "failed" and eng.current == "v1" and set(eng.status_summary()) == {UNVERIFIED}
    monkeypatch.setattr(ue, "Context", real)                          # retry succeeds; unverified answers are force-recomputed
    rep2 = eng.process_revision("v2", s.documents["v2"])
    assert rep2.status == "applied" and eng.current == "v2" and UNVERIFIED not in eng.status_summary()
    assert all("previously_unverified" in a.reasons for a in rep2.audit)


def test_one_failing_answer_does_not_block_the_others(monkeypatch):
    eng, s = boot("nat_tech_01")
    target = s.queries[0]["qid"]
    real = Context.recompute
    def flaky(self, a, mode=None):
        if a.qid == target: raise RuntimeError("model timeout")
        return real(self, a, mode)
    monkeypatch.setattr(Context, "recompute", flaky)
    rep = eng.process_revision("v2", s.documents["v2"])
    assert rep.status == "partial" and eng.records[target].validity == UNVERIFIED and eng.records[target].version_id == "v1"
    assert any(r.validity == VALID for q, r in eng.records.items() if q != target)
    assert any(target in e for e in rep.errors)


def test_failed_save_rolls_back_memory_and_leaves_file_intact(tmp_path, monkeypatch):
    eng, s = boot("nat_policy_03", tmp_path)
    on_disk = open(eng.path).read()
    mem = json.dumps({q: r.to_dict() for q, r in eng.records.items()}, sort_keys=True)
    def die(*a, **k): raise OSError("disk full")
    monkeypatch.setattr(os, "replace", die)
    rep = eng.process_revision("v2", s.documents["v2"])
    monkeypatch.undo()
    assert rep.status == "failed" and eng.current == "v1"
    assert open(eng.path).read() == on_disk                           # file never partially written
    again = UpdateEngine(workdir=str(tmp_path))
    assert again.current == "v1" and set(again.records) == set(eng.records)


def test_persistence_roundtrip_preserves_history_and_status(tmp_path):
    eng, s = boot("nat_policy_03", tmp_path)
    eng.process_revision("v2", s.documents["v2"])
    again = UpdateEngine(workdir=str(tmp_path))
    assert again.current == "v2" and again.order == ["v1", "v2"]
    for q, r in eng.records.items():
        assert again.records[q].to_dict() == r.to_dict()


def test_conflict_and_unparsed_need_review_and_scope_is_abstained():
    eng, s = boot("nat_faq_01")
    eng.process_revision("v2", s.documents["v2"])
    st = next(q["qid"] for q in s.queries if q["key"] == "Nimbus Storage|cost")
    assert eng.records[st].state == "abstain" and eng.records[st].validity == NEEDS_REVIEW
    eng.add_questions({"zz": "Tell me something unrelated and vague"})
    assert eng.records["zz"].validity == NEEDS_REVIEW
    with pytest.raises(Exception):
        eng.add_questions({"zz": "again"})


def test_status_never_valid_without_verified_evidence():
    c = Corpus.from_docs("v2", {"d": "## A\nBasic Plan covers claims up to 3000 dollars."})
    good = AnswerRecord("q", "?", "Basic Plan|claim limit", "value", 3000.0, "direct",
                        citations=[Citation("d#0", "v2", "Basic Plan covers claims up to 3000 dollars")])
    bad = AnswerRecord("q", "?", "Basic Plan|claim limit", "value", 3000.0, "direct",
                       citations=[Citation("d#0", "v2", "Basic Plan covers claims up to 9999 dollars")])
    none = AnswerRecord("q", "?", "Basic Plan|claim limit", "value", 3000.0, "direct")
    failed = AnswerRecord("q", "?", "", "abstain", None, "generation_failed", generation_failed=True)
    assert final_status(good, c)[0] == VALID and final_status(bad, c)[0] == NEEDS_REVIEW
    assert final_status(none, c)[0] == NEEDS_REVIEW and final_status(failed, c)[0] == UNVERIFIED


def test_bounded_retries_with_backoff():
    sleeps, calls = [], {"n": 0}
    eng = UpdateEngine(max_retries=2, backoff_s=1.0, sleep=sleeps.append)
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3: raise TimeoutError("t")
        return "ok"
    assert eng._retry(flaky, "x") == ("ok", 3) and sleeps == [1.0, 2.0]
    with pytest.raises(RuntimeError):
        eng._retry(lambda: (_ for _ in ()).throw(TimeoutError("always")), "y")
