from __future__ import annotations
from typing import Dict, List


def cost_summary(scn_rows: List[dict]) -> Dict[str, float]:
    n = max(len(scn_rows), 1)
    s = lambda k: sum(r[k] for r in scn_rows)
    return {"retrieval_calls": s("retrieval_calls") / n, "generation_calls": s("generation_calls") / n,
            "extraction_calls": s("extraction_calls") / n, "validation_calls": s("validation_calls") / n,
            "total_tokens": s("total_tokens") / n, "est_cost_usd": s("est_cost_usd") / n,
            "modeled_latency_s": s("modeled_latency_s") / n, "wall_s": s("wall_s") / n,
            "answers_recomputed": s("answers_recomputed") / n, "answers_revalidated": s("answers_revalidated") / n}


def savings_vs(base_tokens: float, tokens: float) -> float:
    return 1.0 - tokens / base_tokens if base_tokens else float("nan")
