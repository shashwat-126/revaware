from __future__ import annotations
from typing import Dict, Iterable, List, Set, Tuple

from ..schemas import Edge, Fact, Rule, key_of

CONFIRMED, UNCERTAIN, REJECTED = "confirmed", "uncertain", "rejected"


class DependencyGraph:
    """Directed graph over 'entity|relation' keys. Edge (operand -> derived) carries provenance and a status:
    confirmed  - participates in closures (known dependencies); acyclic
    uncertain  - possible dependency; only reachable with include_uncertain=True (never proof of impact)
    rejected   - kept for audit, ignored everywhere (failed provenance verification)."""
    def __init__(self, version_id: str = ""):
        self.version_id = version_id
        self.nodes: Set[str] = set()
        self.edges: Dict[Tuple[str, str], Edge] = {}
        self.parents: Dict[str, Set[str]] = {}      # confirmed only (keeps pre-Phase-4 semantics)
        self.children: Dict[str, Set[str]] = {}
        self.uparents: Dict[str, Set[str]] = {}     # uncertain only
        self.duplicates = 0                          # edges re-added with the same (src, dst)

    # ---- construction
    def add_node(self, k: str) -> None:
        self.nodes.add(k)

    def _reaches(self, a: str, b: str) -> bool:
        seen, st = set(), [a]
        while st:
            x = st.pop()
            if x == b:
                return True
            for c in self.children.get(x, ()):
                if c not in seen:
                    seen.add(c); st.append(c)
        return False

    def _unlink(self, s: str, t: str) -> None:
        for m, a, b in ((self.parents, t, s), (self.uparents, t, s)):
            if a in m: m[a].discard(b)
        if s in self.children: self.children[s].discard(t)

    def _link(self, e: Edge) -> None:
        if e.status == CONFIRMED:
            self.parents.setdefault(e.target, set()).add(e.source)
            self.children.setdefault(e.source, set()).add(e.target)
        elif e.status == UNCERTAIN:
            self.uparents.setdefault(e.target, set()).add(e.source)

    def add_edge(self, e: Edge) -> bool:
        """Returns False (and adds nothing) if a confirmed edge would create a cycle or any edge is a self-loop."""
        if e.source == e.target:
            return False
        if e.status == CONFIRMED and self._reaches(e.target, e.source):
            return False
        if (e.source, e.target) in self.edges:
            self.duplicates += 1
            self._unlink(e.source, e.target)
        self.nodes.update((e.source, e.target))
        self.edges[(e.source, e.target)] = e
        self._link(e)
        return True

    def remove_edge(self, s: str, t: str) -> None:
        if (s, t) in self.edges:
            del self.edges[(s, t)]
            self._unlink(s, t)

    def set_status(self, s: str, t: str, status: str) -> None:
        e = self.edges[(s, t)]
        self._unlink(s, t)
        e.status = status
        self._link(e)

    @classmethod
    def from_extraction(cls, version_id: str, facts: Iterable[Fact], rules: Iterable[Rule]) -> "DependencyGraph":
        g = cls(version_id)
        for f in facts:
            g.add_node(f.key)
        for r in rules:
            g.add_node(r.key)
            for o in r.operands:
                src = key_of(o, r.relation)
                g.add_node(src)
                g.add_edge(Edge(src, r.key, r.op, r.evidence_span, "rule_parser", CONFIRMED, version_id))
        return g

    # ---- queries
    def edge_set(self, status: str = CONFIRMED) -> Set[Tuple[str, str]]:
        return {k for k, e in self.edges.items() if e.status == status}

    def uncertain_edge_set(self) -> Set[Tuple[str, str]]:
        return self.edge_set(UNCERTAIN)

    def ancestors(self, key: str, include_uncertain: bool = False) -> Set[str]:
        seen, st = set(), list(self.parents.get(key, ())) + (list(self.uparents.get(key, ())) if include_uncertain else [])
        while st:
            x = st.pop()
            if x in seen:
                continue
            seen.add(x)
            st += list(self.parents.get(x, ()))
            if include_uncertain:
                st += list(self.uparents.get(x, ()))
        return seen

    def depth(self, key: str, _memo=None) -> int:
        memo = {} if _memo is None else _memo
        if key in memo:
            return memo[key]
        memo[key] = 0
        ps = self.parents.get(key, ())
        memo[key] = 0 if not ps else 1 + max(self.depth(p, memo) for p in ps)
        return memo[key]

    def is_acyclic(self) -> bool:
        color: Dict[str, int] = {}
        def dfs(u):
            color[u] = 1
            for v in self.children.get(u, ()):
                if color.get(v, 0) == 1 or (color.get(v, 0) == 0 and not dfs(v)):
                    return False
            color[u] = 2
            return True
        return all(dfs(n) for n in list(self.nodes) if color.get(n, 0) == 0)

    def copy(self) -> "DependencyGraph":
        g = DependencyGraph(self.version_id)
        g.nodes = set(self.nodes)
        for (s, t), e in self.edges.items():
            g.edges[(s, t)] = e
            g._link(e)
        return g
