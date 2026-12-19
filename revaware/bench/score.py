"""Scoring.  A submission is  {"system": str, "decisions": [{"scenario_id","qid","action": recompute|revalidate|retain,
"risk": 0..1 (optional)}], "cost": {"tokens": int} (optional)}.   Any system - including a human - can produce it.

Conventions (all stated in the output):
 * 'needs work' = action in {recompute, revalidate}.   Retaining an answer whose label is *affected* is a false retention.
 * label 'ambiguous' is a safe-side item: retaining it blindly counts against the system in ``ambiguous_retained``,
   but it is excluded from precision/recall of the affected class.
 * a missing decision is scored as 'retain' (omission can never help) and is reported.
 * scenario-level bootstrap (1000 resamples, seed 0) gives 95% intervals: items inside one scenario are dependent.
"""
from __future__ import annotations
import random
from collections import defaultdict
from typing import Dict, List

WORK = ("recompute", "revalidate")


def _rate(a, b):
    return a / b if b else float("nan")


def _core(rows: List[dict]) -> Dict[str, float]:
    aff = [r for r in rows if r["label"] == "affected"]; una = [r for r in rows if r["label"] == "unaffected"]
    amb = [r for r in rows if r["label"] == "ambiguous"]
    work = [r for r in rows if r["action"] in WORK]
    tp = sum(r["label"] == "affected" for r in work)
    return dict(n=len(rows), n_affected=len(aff), n_unaffected=len(una), n_ambiguous=len(amb),
                false_retention=_rate(sum(r["action"] == "retain" for r in aff), len(aff)),
                affected_recall=_rate(sum(r["action"] in WORK for r in aff), len(aff)),
                work_precision=_rate(tp, len(work)),
                unnecessary_update=_rate(sum(r["action"] in WORK for r in una), len(una)),
                work_rate=_rate(len(work), len(rows)),
                ambiguous_retained=_rate(sum(r["action"] == "retain" for r in amb), len(amb)))


def _ece(rows: List[dict], bins: int = 10) -> float:
    rs = [r for r in rows if r.get("risk") is not None and r["label"] in ("affected", "unaffected")]
    if not rs: return float("nan")
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        cell = [r for r in rs if lo <= r["risk"] < hi or (b == bins - 1 and r["risk"] == 1.0)]
        if cell:
            tot += len(cell) / len(rs) * abs(sum(r["label"] == "affected" for r in cell) / len(cell) - sum(r["risk"] for r in cell) / len(cell))
    return tot


def safety_work_curve(rows: List[dict]) -> List[dict]:
    """Sweep a risk threshold: work on everything with risk >= t.  Only if every decision carries a risk."""
    rs = [r for r in rows if r["label"] in ("affected", "unaffected")]
    if not rs or any(r.get("risk") is None for r in rs): return []
    pts = []
    for t in sorted({r["risk"] for r in rs} | {0.0, 1.0 + 1e-9}):
        act = [("recompute" if r["risk"] >= t else "retain") for r in rs]
        a = [x for x, r in zip(act, rs) if r["label"] == "affected"]
        pts.append(dict(threshold=t, work_rate=sum(x == "recompute" for x in act) / len(rs), false_retention=_rate(sum(x == "retain" for x in a), len(a))))
    return pts


def _auc_frontier(curve: List[dict]) -> float:
    pts = sorted(((p["work_rate"], p["false_retention"]) for p in curve if p["false_retention"] == p["false_retention"]))
    return sum((x2 - x1) * (y1 + y2) / 2 for (x1, y1), (x2, y2) in zip(pts, pts[1:])) if len(pts) > 1 else float("nan")


def score_submission(items: List[dict], sub: dict, bootstrap: int = 1000, seed: int = 0) -> Dict:
    dec = {(d["scenario_id"], d["qid"]): d for d in sub.get("decisions", [])}
    rows, missing = [], 0
    for it in items:
        for q in it["questions"]:
            if q["impact_label"] is None: continue                    # unlabelled items are never scored
            d = dec.get((it["scenario_id"], q["qid"]))
            if d is None: missing += 1
            if d is not None and d["action"] not in ("recompute", "revalidate", "retain"):
                raise ValueError(f"bad action {d['action']!r} for {it['scenario_id']}/{q['qid']}")
            rows.append(dict(scenario_id=it["scenario_id"], label=q["impact_label"], action=(d or {}).get("action", "retain"), risk=(d or {}).get("risk")))
    out = dict(system=sub.get("system", "?"), missing_decisions=missing, scored_items=len(rows), n_scenarios=len({r["scenario_id"] for r in rows}))
    out.update(_core(rows))
    out["ece"] = _ece(rows)
    curve = safety_work_curve(rows)
    if curve: out["safety_work_curve"] = curve; out["frontier_area"] = _auc_frontier(curve)
    if sub.get("cost", {}).get("tokens") is not None: out["tokens"] = sub["cost"]["tokens"]
    if bootstrap and rows:
        by = defaultdict(list)
        for r in rows: by[r["scenario_id"]].append(r)
        ids, rnd = sorted(by), random.Random(seed)
        draws = defaultdict(list)
        for _ in range(bootstrap):
            samp = [r for s in (rnd.choice(ids) for _ in ids) for r in by[s]]
            c = _core(samp)
            for k in ("false_retention", "work_rate", "unnecessary_update", "affected_recall"):
                if c[k] == c[k]: draws[k].append(c[k])
        out["ci95"] = {k: [sorted(v)[int(0.025 * len(v))], sorted(v)[min(int(0.975 * len(v)), len(v) - 1)]] for k, v in draws.items() if v}
    return out
