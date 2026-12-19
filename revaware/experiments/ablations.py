from __future__ import annotations
from typing import List
from ..impact.uncertainty_policy import RiskModel, UncertaintyConfig, feature_vector
from .baselines import FullRefresh, UncertaintyAware


def uncertainty_policy_variants(risk_model: RiskModel | None = None, t_val: float = 0.1) -> list:
    v = [FullRefresh(),  # == always recompute
         UncertaintyAware("RetainUnlessKnown", UncertaintyConfig(use_uncertainty=False)),
         UncertaintyAware("OldGraphOnly+Uncertainty", UncertaintyConfig(use_new_graph=False)),
         UncertaintyAware("RuleUncertainty", UncertaintyConfig())]
    if risk_model is not None:
        v.append(UncertaintyAware(f"RiskScore(t={t_val})", UncertaintyConfig(risk_model=risk_model, t_val=t_val)))
    return v


def signal_ablations() -> list:
    return [UncertaintyAware("Full", UncertaintyConfig()),
            UncertaintyAware("-unexplained", UncertaintyConfig(use_unexplained=False)),
            UncertaintyAware("-gap", UncertaintyConfig(use_gap=False)),
            UncertaintyAware("-cited_modified", UncertaintyConfig(use_cited_modified=False)),
            UncertaintyAware("-rule_changes", UncertaintyConfig(use_rule_changes=False))]


def fit_risk_model(rows: List[dict]) -> RiskModel:
    """rows: decision signal dicts + 'gold_affected'; only answers without known impact are used."""
    X = [feature_vector(r["signals"]) for r in rows]
    y = [int(r["gold_affected"]) for r in rows]
    return RiskModel().fit(X, y) if X else RiskModel()
