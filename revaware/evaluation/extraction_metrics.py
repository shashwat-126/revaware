from __future__ import annotations
from typing import Dict, Iterable, List, Tuple


def _prf(tp, fp, fn) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def score_facts(pred_facts, gold_facts: List[dict]) -> Dict[str, float]:
    """Entity+relation+normalised value (+unit) matching; scope accuracy and span checks reported separately."""
    P = {(f.entity, f.relation, round(f.value, 6), f.unit) for f in pred_facts}
    G = {(g["entity"], g["relation"], round(g["value"], 6), g["unit"]) for g in gold_facts}
    tp = len(P & G)
    out = _prf(tp, len(P - G), len(G - P))
    ek = {(f.entity, f.relation) for f in pred_facts} & {(g["entity"], g["relation"]) for g in gold_facts}
    out["entity_relation_recall"] = len(ek) / max(len({(g["entity"], g["relation"]) for g in gold_facts}), 1)
    gs = {(g["entity"], g["relation"]): g["scope"] for g in gold_facts if g["scope"]}
    ps = {(f.entity, f.relation): f.scope for f in pred_facts if f.scope}
    out["scope_recall"] = (len(set(gs) & set(ps)) / len(gs)) if gs else 1.0
    out["n_pred"], out["n_gold"], out["tp"] = len(P), len(G), tp
    return out


def span_accuracy(pred_facts, corpus) -> float:
    ok = [f.evidence_span in corpus.chunks[f.chunk_id].text for f in pred_facts]
    return sum(ok) / len(ok) if ok else 1.0
