"""Metrics beyond the core set: macro (scenario-weighted) averages, unsupported answers, abstention quality,
and *final-answer* false retention (the decision-level metric counts a revalidated-but-unchanged answer as 'not retained')."""
from __future__ import annotations
import collections
from typing import Callable, Dict, List

NAN = float("nan")
RETAINED = ("retained", "revalidated_retained")


def macro_by_scenario(rows: List[dict], fn: Callable[[dict], float]) -> Dict[str, float]:
    by = collections.defaultdict(list)
    for r in rows: by[r["scenario_id"]].append(float(fn(r)))
    return {s: sum(v) / len(v) for s, v in by.items()}


def unsupported_answer_rate(rows: List[dict]) -> float:
    """Share of value answers whose citations do not hold in the current corpus (a containment check, not entailment)."""
    v = [r for r in rows if r["final_state"] == "value"]
    return sum(not r["evidence_valid"] for r in v) / len(v) if v else NAN


def abstention_quality(rows: List[dict]) -> Dict[str, float]:
    pred = [r for r in rows if r["final_state"] == "abstain"]; gold = [r for r in rows if r["gold_state"] == "abstain"]
    tp = sum(r["final_state"] == "abstain" and r["gold_state"] == "abstain" for r in rows)
    p = tp / len(pred) if pred else NAN; rc = tp / len(gold) if gold else NAN
    f = 2 * p * rc / (p + rc) if p == p and rc == rc and (p + rc) else NAN
    return dict(abstain_precision=p, abstain_recall=rc, abstain_f1=f, wrongly_answered_unanswerable=
                sum(r["gold_state"] == "abstain" and r["final_state"] == "value" for r in rows) / len(gold) if gold else NAN)


def final_false_retention_rate(rows: List[dict]) -> float:
    """P(answer kept as-is AND wrong | gold says the answer changed)."""
    aff = [r for r in rows if r["gold_impact"] == "affected"]
    return sum(r["outcome"] in RETAINED and not r["correct"] for r in aff) / len(aff) if aff else NAN


def extended(rows: List[dict]) -> Dict[str, float]:
    out = dict(unsupported_answer_rate=unsupported_answer_rate(rows), final_false_retention_rate=final_false_retention_rate(rows),
               decision_false_retention_rate=(sum(r["action"] == "retain" for r in rows if r["gold_impact"] == "affected")
                                              / max(sum(r["gold_impact"] == "affected" for r in rows), 1)))
    out.update(abstention_quality(rows))
    m = macro_by_scenario(rows, lambda r: r["correct"]); out["macro_correctness"] = sum(m.values()) / len(m) if m else NAN
    return out
