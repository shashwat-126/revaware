"""Ablation arms used by scripts/claims_check.py (each isolates ONE design choice)."""
from __future__ import annotations
from .baselines import UncertaintyAware
from ..impact.uncertainty_policy import UncertaintyConfig


class UncertainRecompute(UncertaintyAware):
    """Same impact analysis, but every 'uncertain' answer is recomputed instead of revalidated (isolates the value of revalidation)."""
    def __init__(self, name: str = "UncertainRecompute", cfg=None):
        super().__init__(name, cfg)

    def update(self, ctx, answers):
        decisions = self.analyzer.diagnose(answers, ctx)
        out = {}
        for q, a in answers.items():
            d = decisions[q]
            if d.action in ("recompute", "revalidate"):
                out[q] = ctx.recompute(a); d.outcome = "recomputed"
            else:
                out[q] = ctx.retain(a); d.outcome = "retained"
        return out, decisions


def no_uncertain_state(name: str = "NoUncertainState") -> UncertaintyAware:
    """Retain unless a known dependency changed (the 'uncertain' state switched off, everything else identical)."""
    return UncertaintyAware(name, UncertaintyConfig(use_uncertainty=False))
