"""Learned risk score + conformally calibrated threshold, plugged in as a maintenance method."""
from __future__ import annotations
import math, random
from collections import defaultdict
from typing import Dict, List, Sequence

from ..experiments.baselines import UncertaintyAware
from ..experiments.context import Context, RunConfig
from ..impact.impact_analysis import ImpactAnalyzer, changed_sentences
from ..impact.uncertainty_policy import UncertaintyConfig, classify
from ..schemas import AnswerRecord, Decision
from .crc import CRCResult, crc_threshold, unit_loss
from .features import FEATURES_V2, extra_features, vector_v2


class LogReg:
    """Tiny pure-python logistic regression (L2, optional positive-class weight)."""
    def __init__(self, n: int = len(FEATURES_V2)):
        self.w, self.b = [0.0] * n, 0.0

    @staticmethod
    def _sig(z: float) -> float:
        return 1 / (1 + math.exp(-max(min(z, 30), -30)))

    def predict(self, x: Sequence[float]) -> float:
        return self._sig(sum(w * v for w, v in zip(self.w, x)) + self.b)

    def fit(self, X, y, lr=0.5, epochs=500, l2=1e-3, pos_weight=1.0):
        n = max(len(X), 1)
        for _ in range(epochs):
            gw, gb = [0.0] * len(self.w), 0.0
            for xi, yi in zip(X, y):
                e = (self.predict(xi) - yi) * (pos_weight if yi else 1.0)
                for j, v in enumerate(xi):
                    gw[j] += e * v
                gb += e
            self.w = [w - lr * (g / n + l2 * w) for w, g in zip(self.w, gw)]
            self.b -= lr * gb / n
        return self


# ------------------------------------------------------------------------------------------ data
def collect_rows(scenarios, cfg: RunConfig) -> List[dict]:
    """One row per stored answer: features, whether a known dependency changed (hard), the rule-based action
    of the current system, and the gold label (kept for calibration/evaluation only)."""
    rows = []
    an = ImpactAnalyzer()
    for sc in scenarios:
        ctx = Context(sc, cfg)
        gold = {q["qid"]: q["gold_impact"] for q in sc.queries}
        changes = changed_sentences(ctx.diff, ctx.old, ctx.new)
        for qid, a in ctx.initial_answers().items():
            sig = an.signals(a, ctx, changes)
            base_impact, _, _, _ = classify(sig, UncertaintyConfig(use_uncertainty=False))
            _, rule_action, _, _ = classify(sig, UncertaintyConfig())
            rows.append(dict(scenario_id=sc.scenario_id, qid=qid, hard=base_impact == "affected",
                             y=gold[qid] == "affected", x=vector_v2(sig, extra_features(a, changes)), rule_action=rule_action))
    return rows


def fit_model(rows: List[dict], pos_weight: float = 3.0) -> LogReg:
    soft = [r for r in rows if not r["hard"]]
    m = LogReg(len(rows[0]["x"]) if rows else len(FEATURES_V2))
    if soft and any(r["y"] for r in soft):
        m.fit([r["x"] for r in soft], [int(r["y"]) for r in soft], pos_weight=pos_weight)
    return m


def units_of(rows: List[dict], model: LogReg):
    by = defaultdict(list)
    for r in rows:
        by[r["scenario_id"]].append((model.predict(r["x"]), r["hard"], r["y"]))
    return list(by.values())


def calibrate(model: LogReg, calib_rows: List[dict], alpha: float) -> CRCResult:
    return crc_threshold(units_of(calib_rows, model), alpha)


# ------------------------------------------------------------------------------------------ method
class CalibratedAnalyzer(ImpactAnalyzer):
    """Known dependency change -> recompute (unchanged).  Everything else: risk <= tau -> retain, else revalidate."""
    def __init__(self, model: LogReg, tau: float):
        super().__init__(UncertaintyConfig(use_uncertainty=False))
        self.model, self.tau = model, tau

    def diagnose(self, answers: Dict[str, AnswerRecord], ctx) -> Dict[str, Decision]:
        changes = changed_sentences(ctx.diff, ctx.old, ctx.new)
        out = {}
        for qid, a in answers.items():
            sig = self.signals(a, ctx, changes)
            impact, action, reasons, _ = classify(sig, self.cfg)
            risk = None
            if impact != "affected":
                risk = self.model.predict(vector_v2(sig, extra_features(a, changes)))
                if risk <= self.tau:
                    impact, action, reasons = "unaffected", "retain", [f"risk={risk:.3f}<=tau={self.tau:.3f}"]
                else:
                    impact, action, reasons = "uncertain", "revalidate", [f"risk={risk:.3f}>tau={self.tau:.3f}"]
            out[qid] = Decision(qid, impact, action, reasons, sig, risk)
        return out


class CalibratedUncertaintyAware(UncertaintyAware):
    def __init__(self, model: LogReg, tau: float, name: str = "CalibratedNet"):
        super().__init__(name, UncertaintyConfig(use_uncertainty=False))
        self.analyzer = CalibratedAnalyzer(model, tau)


# ------------------------------------------------------------------------------------------ study
def _policy_actions(rows, policy, model=None, tau=None):
    if policy == "RetainUnlessKnown":
        return ["recompute" if r["hard"] else "retain" for r in rows]
    if policy == "RuleUncertainty":
        return [r["rule_action"] for r in rows]
    if policy == "RevalidateAllSoft":
        return ["recompute" if r["hard"] else "revalidate" for r in rows]
    return ["recompute" if r["hard"] else ("retain" if model.predict(r["x"]) <= tau else "revalidate") for r in rows]


def _metrics(rows, actions) -> dict:
    by = defaultdict(list)
    for r, a in zip(rows, actions):
        by[r["scenario_id"]].append((r, a))
    per = [sum(1 for r, a in v if r["y"] and a == "retain") / len(v) for v in by.values()]
    aff = [(r, a) for r, a in zip(rows, actions) if r["y"]]
    una = [(r, a) for r, a in zip(rows, actions) if not r["y"]]
    f = lambda a, b: a / b if b else float("nan")
    return dict(stale_retained_per_scenario=sum(per) / len(per) if per else float("nan"),
                false_retention=f(sum(a == "retain" for _, a in aff), len(aff)),
                work_rate=f(sum(a != "retain" for a in actions), len(actions)),
                unnecessary_update=f(sum(a != "retain" for _, a in una), len(una)), n=len(rows), n_scenarios=len(by))


def auc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Mann-Whitney AUC (ties count half); NaN if one class is missing."""
    pos = [s for s, y in zip(scores, labels) if y]; neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def group_cv(rows: List[dict], alphas: Sequence[float] = (0.02, 0.05, 0.10), repeats: int = 30, seed: int = 0,
             fracs=(0.4, 0.3, 0.3)) -> List[dict]:
    """Scenario-grouped repeated splits: train (fit risk model) / calibrate (CRC) / test."""
    sids = sorted({r["scenario_id"] for r in rows})
    out = []
    for rep in range(repeats):
        rnd = random.Random(seed * 1000 + rep)
        rnd.shuffle(sids)
        a = int(len(sids) * fracs[0]); b = a + int(len(sids) * fracs[1])
        part = lambda ids: [r for r in rows if r["scenario_id"] in set(ids)]
        train, calib, test = part(sids[:a]), part(sids[a:b]), part(sids[b:])
        model = fit_model(train)
        soft_test = [r for r in test if not r["hard"]]
        model_auc = auc([model.predict(r["x"]) for r in soft_test], [r["y"] for r in soft_test])
        for pol in ("RetainUnlessKnown", "RuleUncertainty", "RevalidateAllSoft"):
            out.append(dict(repeat=rep, policy=pol, alpha=float("nan"), tau=float("nan"), feasible=None,
                            **_metrics(test, _policy_actions(test, pol))))
        for al in alphas:
            res = calibrate(model, calib, al)
            out.append(dict(repeat=rep, policy="CalibratedNet", alpha=al, tau=res.tau, feasible=res.feasible,
                            auc=model_auc, **_metrics(test, _policy_actions(test, "CalibratedNet", model, res.tau))))
    return out
