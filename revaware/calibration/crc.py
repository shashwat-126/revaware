"""Conformal risk control (Angelopoulos et al., 2022) for the 'retain without checking' decision.

Setting.  Each stored answer i of scenario s has a risk score r_i (higher = more likely stale), a flag ``hard``
(a known dependency changed -> always recompute, never a retention candidate) and a label y_i (the gold says its
answer changed).  Policy(tau): a non-hard answer is RETAINED iff r_i <= tau, otherwise it is sent to revalidation.

Loss of a scenario s:   L_s(tau) = mean_{i in s} 1[ y_i and not hard_i and r_i <= tau ]   in [0, 1]
('the share of this scenario's answers that were stale yet kept').  L_s is non-decreasing in tau.

Guarantee.  If the calibration scenarios and a new scenario are exchangeable, choosing
    tau_hat = max{ tau : n/(n+1) * mean_s L_s(tau) + B/(n+1) <= alpha },  B = 1
gives  E[ L_new(tau_hat) ] <= alpha.   (Conformal risk control, Thm 1.)  The unit is the SCENARIO, not the answer,
because answers inside one scenario are strongly dependent; exchangeability across scenarios is the assumption
that must be defended (see docs/NEXT_PHASE.md).  The guarantee is marginal (an average over calibration draws and
new scenarios), not conditional on a particular scenario, and it is about *decision-level* retention.
If n < B/alpha - 1 no tau is certifiably safe: we return tau = -1 (retain nothing soft) and feasible = False.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Sequence, Tuple

Row = Tuple[float, bool, bool]          # (risk, hard, y_stale)
NONE = -1.0                              # tau that retains no soft answer


def unit_loss(rows: Sequence[Row], tau: float) -> float:
    if not rows:
        return 0.0
    return sum(1 for r, hard, y in rows if y and not hard and r <= tau) / len(rows)


@dataclass
class CRCResult:
    tau: float
    alpha: float
    n_units: int
    emp_risk: float        # mean calibration loss at tau
    bound: float           # n/(n+1) * emp_risk + B/(n+1)
    feasible: bool         # some tau satisfies the inequality (and so the guarantee applies)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def crc_threshold(units: Sequence[Sequence[Row]], alpha: float, B: float = 1.0) -> CRCResult:
    n = len(units)
    if n == 0:
        return CRCResult(NONE, alpha, 0, 0.0, B, False)
    cands = sorted({NONE} | {r for rows in units for r, _, _ in rows})
    best = None
    for t in cands:
        emp = sum(unit_loss(u, t) for u in units) / n
        bound = n / (n + 1) * emp + B / (n + 1)
        if bound <= alpha:
            best = (t, emp, bound)          # L is monotone, so the last feasible candidate is the sup
    if best is None:
        emp = sum(unit_loss(u, NONE) for u in units) / n
        return CRCResult(NONE, alpha, n, emp, n / (n + 1) * emp + B / (n + 1), False)
    return CRCResult(best[0], alpha, n, best[1], best[2], True)
