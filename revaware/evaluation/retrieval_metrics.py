"""Rank-based retrieval metrics with binary relevance (relevant = gold evidence chunk ids)."""
from __future__ import annotations
import math
from typing import Iterable, Sequence


def recall_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    g = set(gold)
    return len(set(ranked[:k]) & g) / len(g) if g else float("nan")


def precision_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    g = set(gold)
    return len(set(ranked[:k]) & g) / k if k else float("nan")


def mrr(ranked: Sequence[str], gold: Iterable[str]) -> float:
    g = set(gold)
    for i, c in enumerate(ranked, 1):
        if c in g:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float:
    g = set(gold)
    if not g:
        return float("nan")
    dcg = sum(1.0 / math.log2(i + 1) for i, c in enumerate(ranked[:k], 1) if c in g)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(g), k) + 1))
    return dcg / idcg
