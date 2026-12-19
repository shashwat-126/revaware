from __future__ import annotations
import re
from collections import Counter
from math import sqrt


def tokens(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


def jaccard(a: str, b: str) -> float:
    A, B = set(tokens(a)), set(tokens(b))
    if A or B:
        return len(A & B) / len(A | B)
    return 1.0


def char_cosine(a: str, b: str, n: int = 3) -> float:
    def g(t):
        t = " " + " ".join(tokens(t)) + " "
        return Counter(t[i:i + n] for i in range(max(len(t) - n + 1, 0)))
    ga, gb = g(a), g(b)
    num = sum(ga[k] * gb.get(k, 0) for k in ga)
    den = sqrt(sum(v * v for v in ga.values())) * sqrt(sum(v * v for v in gb.values()))
    return num / den if den else 1.0


def semantic_change(old: str, new: str) -> dict:
    return {"jaccard": jaccard(old, new), "char_cosine": char_cosine(old, new)}
