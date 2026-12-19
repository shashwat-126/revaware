"""Inter-annotator agreement: categorical labels (Cohen's kappa) and edge sets (precision/recall/F1/Jaccard)."""
from __future__ import annotations
from collections import Counter
from typing import Dict, Hashable, Iterable, List, Sequence, Set, Tuple


def percent_agreement(a: Sequence, b: Sequence) -> float:
    assert len(a) == len(b) and a, "label sequences must be non-empty and aligned"
    return sum(x == y for x, y in zip(a, b)) / len(a)


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Unweighted Cohen's kappa; returns 1.0 when both annotators use one identical label throughout
    (chance agreement is 1, kappa undefined -> reported as perfect agreement, flagged by the caller via n_labels)."""
    po = percent_agreement(a, b)
    n = len(a); ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return 1.0 if pe >= 1.0 else (po - pe) / (1 - pe)


def fleiss_kappa(ratings: Sequence[Sequence]) -> float:
    """Fleiss' kappa. `ratings[i]` = the labels given to item i by its raters (same number of raters for every item, >= 2)."""
    n = len(ratings[0]); assert n >= 2 and all(len(r) == n for r in ratings), "every item needs the same number (>= 2) of ratings"
    cats = sorted({x for r in ratings for x in r}); N = len(ratings)
    P_i = [(sum(Counter(r)[c] ** 2 for c in cats) - n) / (n * (n - 1)) for r in ratings]
    p_j = [sum(Counter(r)[c] for r in ratings) / (N * n) for c in cats]
    Pe = sum(p * p for p in p_j); Pbar = sum(P_i) / N
    return 1.0 if Pe >= 1.0 else (Pbar - Pe) / (1 - Pe)


def edge_agreement(ref: Iterable[Tuple[str, str]], other: Iterable[Tuple[str, str]]) -> Dict[str, float]:
    A, B = set(ref), set(other)
    tp = len(A & B)
    p = tp / len(B) if B else float("nan"); r = tp / len(A) if A else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and (p + r) else float("nan")
    return {"precision": p, "recall": r, "f1": f, "jaccard": tp / len(A | B) if A | B else 1.0}


def interpret_kappa(k: float) -> str:
    return ("poor" if k < 0.2 else "fair" if k < 0.4 else "moderate" if k < 0.6 else "substantial" if k < 0.8 else "almost perfect")


def disagreements(keys: Sequence[Hashable], a: Sequence, b: Sequence) -> List[Tuple[Hashable, object, object]]:
    return [(k, x, y) for k, x, y in zip(keys, a, b) if x != y]
