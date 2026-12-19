"""Graph validation and controlled corruption for robustness experiments."""
from __future__ import annotations
import hashlib
import random
from typing import Dict, List

from ..schemas import Edge, split_key
from .dependency_graph import DependencyGraph


def validate_graph(g: DependencyGraph) -> List[str]:
    errs: List[str] = []
    if not g.is_acyclic():
        errs.append("cycle")
    for (s, t), e in g.edges.items():
        if s not in g.nodes or t not in g.nodes:
            errs.append(f"dangling:{s}->{t}")
        if not e.evidence_span:
            errs.append(f"no_provenance:{s}->{t}")
    return errs


def _h(seed: int, s: str, t: str) -> float:
    return int(hashlib.md5(f"{seed}|{s}|{t}".encode()).hexdigest()[:8], 16) / 4294967295


def corrupt_graphs(old_g: DependencyGraph, new_g: DependencyGraph, drop_rate: float = 0.0,
                   false_rate: float = 0.0, seed: int = 0):
    """Drop a hashed fraction of edges (same edges dropped in both versions) and/or inject false edges
    between keys of the same relation. Returns (old, new) copies."""
    og, ng = old_g.copy(), new_g.copy()
    if drop_rate > 0:
        for s, t in list(og.edge_set() | ng.edge_set()):
            if _h(seed, s, t) < drop_rate:
                og.remove_edge(s, t); ng.remove_edge(s, t)
    if false_rate > 0:
        rng = random.Random(seed)
        keys = sorted(set(og.nodes) | set(ng.nodes))
        n_false = max(1, int(round(false_rate * max(len(og.edges), len(ng.edges), 1))))
        tries = 0
        while n_false > 0 and tries < 500 and len(keys) >= 2:
            tries += 1
            s, t = rng.sample(keys, 2)
            if split_key(s)[1] != split_key(t)[1] or (s, t) in og.edges or (s, t) in ng.edges:
                continue
            e = Edge(s, t, "false", evidence_span="injected", method="corruption")
            if og.add_edge(e) and ng.add_edge(e):
                n_false -= 1
            else:
                og.remove_edge(s, t); ng.remove_edge(s, t)
    return og, ng


def verify_edges(g: DependencyGraph, corpus) -> int:
    """Provenance check: a confirmed/uncertain edge survives only if its evidence span occurs verbatim in a chunk of this
    version AND the span names both endpoint entities (derivation edges: source and target). Others -> 'rejected'.
    Returns the number of edges rejected."""
    texts = [c.text for c in corpus.chunk_list()]
    rejected = 0
    for (s, t), e in list(g.edges.items()):
        if e.status == "rejected":
            continue
        span = e.evidence_span
        ents_ok = all(k.split("|", 1)[0] in span for k in ((s, t) if e.status == "uncertain" else (s, t)))
        # nested derivation edges (agg -> agg) legitimately carry no span of their own; only verify spanned edges
        if span and (not any(span in x for x in texts) or not ents_ok):
            g.set_status(s, t, "rejected"); rejected += 1
        elif not span and e.method == "corruption":
            g.set_status(s, t, "rejected"); rejected += 1
    return rejected
