from __future__ import annotations
from typing import Dict, List


def answer_metrics(rows: List[dict]) -> Dict[str, float]:
    f = lambda a, b: a / b if b else float("nan")
    n = len(rows)
    val = [r for r in rows if r["final_state"] == "value"]
    gold_abs = [r for r in rows if r["gold_state"] == "abstain"]
    retained = [r for r in rows if r["outcome"] in ("retained", "revalidated_retained")]
    return {
        "n_queries": n,
        "answer_correctness": f(sum(r["correct"] for r in rows), n),
        "stale_answer_rate": f(sum(r["stale"] for r in rows), n),
        "safe_retention_rate": f(sum(r["correct"] for r in retained), len(retained)),
        "evidence_version_correctness": f(sum(r["evidence_valid"] for r in val), len(val)),
        "abstention_correctness": f(sum(r["final_state"] == "abstain" for r in gold_abs), len(gold_abs)),
        "recompute_rate": f(sum(r["outcome"] in ("recomputed", "revalidated_recomputed") for r in rows), n),
        "revalidate_rate": f(sum(r["action"] == "revalidate" for r in rows), n),
        "retain_rate": f(sum(r["outcome"] == "retained" for r in rows), n),
    }
