from __future__ import annotations
import random
from typing import Callable, List, Sequence, Tuple


def bootstrap_ratio(nums: Sequence[float], dens: Sequence[float], n_boot: int = 500, seed: int = 0) -> Tuple[float, float, float]:
    """Scenario-level percentile bootstrap of a pooled ratio sum(num)/sum(den)."""
    n = len(nums)
    tot_d = sum(dens)
    point = sum(nums) / tot_d if tot_d else float("nan")
    if n < 2: return point, point, point
    rng = random.Random(seed); vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        d = sum(dens[i] for i in idx)
        if d: vals.append(sum(nums[i] for i in idx) / d)
    vals.sort()
    return point, vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def bootstrap_paired_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 500, seed: int = 0) -> Tuple[float, float, float]:
    """Mean paired scenario-level difference a-b with percentile CI."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = sum(d) / n
    if n < 2: return mean, mean, mean
    rng = random.Random(seed); ms = []
    for _ in range(n_boot):
        ms.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    ms.sort()
    return mean, ms[int(0.025 * len(ms))], ms[int(0.975 * len(ms)) - 1]


def bootstrap_mean(x: Sequence[float], n_boot: int = 500, seed: int = 0) -> Tuple[float, float, float]:
    return bootstrap_ratio(list(x), [1.0] * len(x), n_boot, seed)
