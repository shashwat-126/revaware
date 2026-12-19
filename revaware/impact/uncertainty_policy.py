"""Transparent rule-based uncertainty policy + optional logistic risk model.

Principle: low graph confidence is never treated as proof that an answer is unaffected.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

RISK_FEATURES = ["unexplained", "gap", "cited_modified", "depth", "n_changed_chunks"]


class RiskModel:
    """Tiny pure-python logistic regression (fit on a held-out calibration split)."""
    def __init__(self):
        self.w = [0.0] * len(RISK_FEATURES); self.b = 0.0

    @staticmethod
    def _sig(z): return 1 / (1 + math.exp(-max(min(z, 30), -30)))

    def predict(self, x: List[float]) -> float:
        return self._sig(sum(w * v for w, v in zip(self.w, x)) + self.b)

    def fit(self, X: List[List[float]], y: List[int], lr=0.3, epochs=400, l2=1e-3):
        n = max(len(X), 1)
        for _ in range(epochs):
            gw = [0.0] * len(self.w); gb = 0.0
            for xi, yi in zip(X, y):
                err = self.predict(xi) - yi
                for j, v in enumerate(xi): gw[j] += err * v
                gb += err
            self.w = [w - lr * (g / n + l2 * w) for w, g in zip(self.w, gw)]
            self.b -= lr * gb / n
        return self


def feature_vector(sig: dict) -> List[float]:
    return [float(sig["unexplained"]), float(sig["gap"]), float(sig["cited_modified"]),
            float(sig["depth"]) / 3.0, min(float(sig["n_changed_chunks"]), 10.0) / 10.0]


@dataclass
class UncertaintyConfig:
    use_uncertainty: bool = True          # False -> 'retain unless a known dependency changed'
    use_rule_changes: bool = True
    use_new_graph: bool = True            # union of old+new graph ancestors (False -> old graph only)
    use_unexplained: bool = True
    use_gap: bool = True
    use_cited_modified: bool = True
    use_unparsed_guard: bool = True       # unparsed question + non-empty revision -> revalidate (never silently retain); False = pre-Phase-1 behaviour
    use_uncertain_edges: bool = True      # no effect unless the graphs contain uncertain edges (RunConfig.uncertain_edges)
    risk_model: Optional[RiskModel] = None
    t_val: float = 0.1


def classify(sig: dict, cfg: UncertaintyConfig) -> Tuple[str, str, List[str], Optional[float]]:
    reasons = []
    if sig["evidence_deleted"]: reasons.append("cited_evidence_deleted")
    if sig["known_value_change"]: reasons.append("changed_fact_in_dependency_closure")
    if cfg.use_rule_changes and sig["rule_changed"]: reasons.append("derivation_rule_changed")
    if reasons:
        return "affected", "recompute", reasons, None
    if not cfg.use_uncertainty:
        return "unaffected", "retain", ["no_known_impact"], None
    if cfg.use_unparsed_guard and sig.get("unparsed"):
        return "uncertain", "revalidate", ["unparsed_query_cannot_check_dependencies"], None
    if cfg.use_uncertain_edges and sig.get("uncertain_edge"):
        return "uncertain", "revalidate", ["changed_through_uncertain_dependency"], None
    if cfg.risk_model is not None:
        risk = cfg.risk_model.predict(feature_vector(sig))
        if risk >= cfg.t_val:
            return "uncertain", "revalidate", [f"risk={risk:.3f}>=t_val"], risk
        return "unaffected", "retain", [f"risk={risk:.3f}<t_val"], risk
    if cfg.use_unexplained and sig["unexplained"]: reasons.append("unexplained_change_touches_dependency_topic")
    if cfg.use_gap and sig["gap"]: reasons.append("dependency_coverage_gap")
    if cfg.use_cited_modified and sig["cited_modified"]: reasons.append("cited_chunk_modified")
    if reasons:
        return "uncertain", "revalidate", reasons, None
    return "unaffected", "retain", ["all_dependencies_checked_unchanged"], None
