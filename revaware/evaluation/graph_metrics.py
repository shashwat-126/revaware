from __future__ import annotations
from typing import Dict, List, Set, Tuple
from .extraction_metrics import _prf


def score_edges(pred_edges: Set[Tuple[str, str]], gold_edges: List[dict]) -> Dict[str, float]:
    G = {(e["source"], e["target"]) for e in gold_edges}
    out = _prf(len(pred_edges & G), len(pred_edges - G), len(G - pred_edges))
    out["false_edge_rate"] = len(pred_edges - G) / len(pred_edges) if pred_edges else 0.0
    out["missing_edge_rate"] = len(G - pred_edges) / len(G) if G else 0.0
    return out


def _anc(edges: Set[Tuple[str, str]], key: str) -> Set[str]:
    par = {}
    for s, t in edges: par.setdefault(t, set()).add(s)
    out, st = set(), list(par.get(key, ()))
    while st:
        x = st.pop()
        if x in out: continue
        out.add(x); st += list(par.get(x, ()))
    return out


def path_recall(pred_edges: Set[Tuple[str, str]], gold_edges: List[dict]) -> float:
    """Fraction of gold (ancestor -> derived key) reachability pairs present in the predicted graph."""
    G = {(e["source"], e["target"]) for e in gold_edges}
    targets = {t for _, t in G}
    tot = hit = 0
    for t in targets:
        ga, pa = _anc(G, t), _anc(pred_edges, t)
        tot += len(ga); hit += len(ga & pa)
    return hit / tot if tot else 1.0
