"""Paired scenario-level inference with multiple-comparison control (plan 7.5)."""
from __future__ import annotations
import itertools, math, random, statistics
from typing import Dict, Sequence

from ..experiments.statistics import bootstrap_paired_diff


def exact_sign_test(diffs: Sequence[float]) -> float:
    """Two-sided exact binomial sign test; zero differences are dropped (standard)."""
    nz = [d for d in diffs if d != 0]; n = len(nz)
    if n == 0: return 1.0
    k = min(sum(d > 0 for d in nz), sum(d < 0 for d in nz))
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_permutation_test(a: Sequence[float], b: Sequence[float], n_perm: int = 20000, seed: int = 0) -> float:
    """Sign-flip permutation test on the mean paired difference (exact when n <= 14, Monte Carlo otherwise)."""
    d = [x - y for x, y in zip(a, b)]; n = len(d)
    if n == 0 or all(x == 0 for x in d): return 1.0
    obs = abs(sum(d))
    if n <= 14:
        hits = sum(abs(sum(s * x for s, x in zip(signs, d))) >= obs - 1e-12 for signs in itertools.product((1, -1), repeat=n))
        return hits / 2 ** n
    rng = random.Random(seed)
    hits = sum(abs(sum(rng.choice((1, -1)) * x for x in d)) >= obs - 1e-12 for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


def paired_effect(a: Sequence[float], b: Sequence[float], seed: int = 0) -> Dict[str, float]:
    """a - b over scenarios: n, absolute mean difference, bootstrap CI, paired Cohen's dz, two p-values."""
    d = [x - y for x, y in zip(a, b)]; n = len(d)
    mean, lo, hi = bootstrap_paired_diff(a, b, seed=seed)
    sd = statistics.pstdev(d) if n > 1 else 0.0
    return dict(n=n, mean_diff=mean, ci_lo=lo, ci_hi=hi, dz=(mean / sd if sd else float("nan")),
                p_sign=exact_sign_test(d), p_perm=paired_permutation_test(a, b, seed=seed))
