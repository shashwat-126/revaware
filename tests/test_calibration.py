import math, random
import pytest
from revaware.calibration import crc_threshold, unit_loss, CalibratedAnalyzer, LogReg, collect_rows, group_cv
from revaware.calibration.crc import NONE
from revaware.calibration.features import extra_features
from revaware.calibration.net import auc
from revaware.engine.update_engine import DEFAULT_CFG
from revaware.experiments.context import Context, RunConfig
from revaware.scenarios import load_scenarios
from revaware.schemas import AnswerRecord


def test_unit_loss_counts_only_stale_soft_retained():
    rows = [(0.1, False, True), (0.9, False, True), (0.2, True, True), (0.3, False, False)]
    assert unit_loss(rows, 0.5) == 1 / 4            # only the first row is stale, soft and retained
    assert unit_loss(rows, 1.0) == 2 / 4
    assert unit_loss(rows, NONE) == 0.0


def test_crc_infeasible_when_too_few_units():
    units = [[(0.5, False, False)] for _ in range(5)]
    r = crc_threshold(units, alpha=0.05)               # needs n >= 19
    assert not r.feasible and r.tau == NONE


def test_crc_picks_largest_safe_threshold_on_clean_data():
    # stale answers all have high risk, so a high threshold is still safe
    units = [[(0.1, False, False), (0.2, False, False), (0.9, False, True)] for _ in range(40)]
    r = crc_threshold(units, alpha=0.1)
    assert r.feasible and 0.2 <= r.tau < 0.9


def test_crc_guarantee_holds_in_simulation():
    """E[loss of a NEW exchangeable unit at the calibrated tau] <= alpha (checked by Monte Carlo)."""
    rnd = random.Random(1)

    def unit():
        rows = []
        for _ in range(8):
            r = rnd.random()
            rows.append((r, False, rnd.random() < 0.7 * r * r))
        return rows
    alpha, losses = 0.10, []
    for _ in range(600):
        cal = [unit() for _ in range(40)]
        res = crc_threshold(cal, alpha)
        losses.append(unit_loss(unit(), res.tau))
    m = sum(losses) / len(losses)
    se = math.sqrt(sum((x - m) ** 2 for x in losses) / len(losses) / len(losses))
    assert m <= alpha + 3 * se, (m, se)


def test_auc():
    assert auc([0.9, 0.8, 0.1], [True, True, False]) == 1.0
    assert auc([0.1, 0.2], [True, True]) != auc([0.1, 0.2], [True, True])      # NaN: one class missing


def test_extra_features_detect_overlap_and_value():
    a = AnswerRecord(qid="q", query="What is the cost of Nimbus Storage?", key="Nimbus Storage|cost", state="value", value=20.0, reason="")
    f = extra_features(a, [("c1", "Several users report that Nimbus Storage costs 25 dollars per month."), ("c2", "It costs 20 dollars.")])
    assert f["entity_in_change"] == 1.0 and f["value_in_change"] == 1.0 and f["topic_overlap"] > 0.5
    g = extra_features(a, [("c1", "The office is closed on Sunday.")])
    assert g["entity_in_change"] == 0.0 and g["value_in_change"] == 0.0 and g["topic_overlap"] == 0.0


@pytest.fixture(scope="module")
def faq():
    sc = [s for s in load_scenarios("data/scenarios/natural") if s.scenario_id == "nat_faq_01"][0]
    return sc, Context(sc, RunConfig(**DEFAULT_CFG))


def test_analyzer_hard_changes_always_recompute_and_tau_controls_retention(faq):
    sc, ctx = faq
    answers = ctx.initial_answers()
    zero = LogReg()                                       # risk = 0.5 for everything
    keep = CalibratedAnalyzer(zero, tau=1.0).diagnose(answers, ctx)
    check = CalibratedAnalyzer(zero, tau=-1.0).diagnose(answers, ctx)
    for qid in answers:
        if keep[qid].reasons and "changed_fact_in_dependency_closure" in keep[qid].reasons:
            assert keep[qid].action == check[qid].action == "recompute"
        else:
            assert keep[qid].action == "retain" and check[qid].action == "revalidate"


def test_collect_rows_and_cv_run_end_to_end():
    scs = load_scenarios("data/scenarios/natural")[:5]
    rows = collect_rows(scs, RunConfig(**DEFAULT_CFG))
    assert rows and {"scenario_id", "hard", "y", "x", "rule_action"} <= set(rows[0])
    out = group_cv(rows, alphas=(0.1,), repeats=2, seed=0)
    assert {r["policy"] for r in out} >= {"CalibratedNet", "RuleUncertainty", "RetainUnlessKnown"}
