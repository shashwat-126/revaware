from __future__ import annotations
from typing import Dict, List


def categorize(r: dict) -> str:
    """Assign one primary failure category to a query row (or 'ok' / 'unnecessary_recompute')."""
    if not r["correct"]:
        if r["stale"] and r["action"] == "retain":
            return "unsafe_retention:graph_incomplete" if r.get("gap_or_missing") else "unsafe_retention"
        if r["outcome"] in ("recomputed", "revalidated_recomputed"):
            return "retrieval_or_generation_failure"
        if not r.get("evidence_valid", True):
            return "invalid_citation"
        return "other_incorrect"
    if r["gold_impact"] == "unaffected" and r["outcome"] in ("recomputed", "revalidated_recomputed"):
        return "unnecessary_recompute"
    return "ok"


def failure_table(rows: List[dict]) -> List[Dict]:
    from collections import Counter
    c = Counter((r["method"], categorize(r)) for r in rows)
    return [{"method": m, "category": k, "count": v} for (m, k), v in sorted(c.items())]
