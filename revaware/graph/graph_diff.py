from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Set, Tuple

from .dependency_graph import DependencyGraph


def fact_table(facts) -> Dict[str, set]:
    d = defaultdict(set)
    for f in facts:
        d[f.key].add((f.value, f.scope, f.supersedes))
    return d


def rule_table(rules) -> Dict[str, set]:
    d = defaultdict(set)
    for r in rules:
        d[r.key].add(r.signature())
    return d


@dataclass
class GraphDiff:
    added_edges: Set[Tuple[str, str]] = field(default_factory=set)
    removed_edges: Set[Tuple[str, str]] = field(default_factory=set)
    changed_keys: Set[str] = field(default_factory=set)
    rule_changed: Set[str] = field(default_factory=set)
    added_keys: Set[str] = field(default_factory=set)
    removed_keys: Set[str] = field(default_factory=set)


def diff_graphs(old_g: DependencyGraph, new_g: DependencyGraph, old_ext, new_ext) -> GraphDiff:
    of, nf = fact_table(old_ext.facts), fact_table(new_ext.facts)
    orl, nrl = rule_table(old_ext.rules), rule_table(new_ext.rules)
    d = GraphDiff()
    d.added_edges = new_g.edge_set() - old_g.edge_set()
    d.removed_edges = old_g.edge_set() - new_g.edge_set()
    d.changed_keys = {k for k in set(of) | set(nf) if of.get(k, set()) != nf.get(k, set())}
    d.rule_changed = {k for k in set(orl) | set(nrl) if orl.get(k, set()) != nrl.get(k, set())}
    d.added_keys = set(new_g.nodes) - set(old_g.nodes)
    d.removed_keys = set(old_g.nodes) - set(new_g.nodes)
    return d
