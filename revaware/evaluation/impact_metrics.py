from __future__ import annotations
from typing import Dict, List


def impact_metrics(rows: List[dict]) -> Dict[str, float]:
    """rows need: gold_impact, action (recompute|revalidate|retain), impact (affected|uncertain|unaffected)."""
    aff = [r for r in rows if r["gold_impact"] == "affected"]
    una = [r for r in rows if r["gold_impact"] == "unaffected"]
    flagged = [r for r in rows if r["action"] in ("recompute", "revalidate")]
    unc = [r for r in rows if r["impact"] == "uncertain"]
    tp = sum(r["gold_impact"] == "affected" for r in flagged)
    strict_tp = sum(r["gold_impact"] == "affected" and r["impact"] == "affected" for r in rows)
    det = [r for r in rows if r["impact"] == "affected"]
    missed_by_known = [r for r in aff if r["impact"] != "affected"]
    f = lambda a, b: a / b if b else float("nan")
    prec, rec = f(tp, len(flagged)), f(tp, len(aff))
    return {
        "impact_precision": prec, "impact_recall": rec,
        "impact_f1": f(2 * prec * rec, prec + rec) if prec == prec and rec == rec else float("nan"),
        "known_precision": f(strict_tp, len(det)), "known_recall": f(strict_tp, len(aff)),
        "uncertain_precision": f(sum(r["gold_impact"] == "affected" for r in unc), len(unc)),
        "uncertain_recall_of_missed": f(sum(r["impact"] == "uncertain" for r in missed_by_known), len(missed_by_known)),
        "false_retention_rate": f(sum(r["action"] == "retain" for r in aff), len(aff)),
        "unnecessary_update_rate": f(sum(r["action"] in ("recompute", "revalidate") for r in una), len(una)),
        "unnecessary_recompute_rate": f(sum(r["action"] == "recompute" for r in una), len(una)),
    }
