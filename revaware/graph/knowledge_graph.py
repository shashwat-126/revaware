"""Typed, version-aware provenance graph (plan section 5.1-5.3).

Node types : document, docver, chunk (evidence), fact (an extracted *instance*), derived, question, answer
Edge types : CONTAINS (docver->chunk, chunk->fact), DERIVED_FROM (derived->fact|derived), SUPPORTED_BY (answer->chunk),
             ANSWERS (answer->question), SUPERSEDES (newer docver->older docver, newer fact->older fact),
             CONTRADICTS (fact<->fact, same key, different value, no supersession), POSSIBLY_DEPENDS_ON (derived->fact, uncertain)
Old versions are never overwritten: every node carries its version, so what supported an answer when it was generated can be rebuilt.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

CONTAINS, DERIVED_FROM, SUPPORTED_BY, ANSWERS = "CONTAINS", "DERIVED_FROM", "SUPPORTED_BY", "ANSWERS"
SUPERSEDES, CONTRADICTS, POSSIBLY = "SUPERSEDES", "CONTRADICTS", "POSSIBLY_DEPENDS_ON"
SAME_VERSION = {CONTAINS, DERIVED_FROM, POSSIBLY}
NODE_TYPES = {"document", "docver", "chunk", "fact", "derived", "question", "answer"}
EDGE_TYPES = {CONTAINS, DERIVED_FROM, SUPPORTED_BY, ANSWERS, SUPERSEDES, CONTRADICTS, POSSIBLY}


@dataclass
class KG:
    nodes: Dict[str, dict] = field(default_factory=dict)
    edges: List[dict] = field(default_factory=list)
    _seen: Counter = field(default_factory=Counter)

    def add_node(self, nid: str, ntype: str, **attrs) -> str:
        self.nodes.setdefault(nid, dict(type=ntype, **attrs))
        return nid

    def add_edge(self, src: str, dst: str, etype: str, **attrs) -> None:
        self._seen[(src, dst, etype)] += 1
        if self._seen[(src, dst, etype)] == 1:
            self.edges.append(dict(src=src, dst=dst, type=etype, **attrs))
        else:
            self.edges.append(dict(src=src, dst=dst, type=etype, **attrs))   # kept: validation reports the duplicate

    # ------------------------------------------------------------------ validation (plan 5.3)
    def validate(self, versions: List[str]) -> List[dict]:
        issues: List[dict] = []
        rank = {v: i for i, v in enumerate(versions)}
        for (s, d, t), n in self._seen.items():
            if n > 1: issues.append(dict(code="duplicate_edge", edge=(s, d, t), count=n))
        out_by, in_by = defaultdict(list), defaultdict(list)
        for e in self.edges:
            if e["type"] not in EDGE_TYPES: issues.append(dict(code="unknown_edge_type", edge=e["type"]))
            if e["src"] not in self.nodes or e["dst"] not in self.nodes:
                issues.append(dict(code="dangling_reference", edge=(e["src"], e["dst"], e["type"]))); continue
            out_by[e["src"]].append(e); in_by[e["dst"]].append(e)
            sv, dv = self.nodes[e["src"]].get("version"), self.nodes[e["dst"]].get("version")
            if e["type"] in SAME_VERSION and sv != dv:
                issues.append(dict(code="wrong_version_link", edge=(e["src"], e["dst"], e["type"]), versions=(sv, dv)))
            if e["type"] == SUPERSEDES and not (sv in rank and dv in rank and rank[sv] > rank[dv]):
                issues.append(dict(code="wrong_version_link", edge=(e["src"], e["dst"], e["type"]), versions=(sv, dv)))
            if e["type"] == SUPPORTED_BY and sv != dv:
                issues.append(dict(code="wrong_version_link", edge=(e["src"], e["dst"], e["type"]), versions=(sv, dv)))
            if e["type"] in (DERIVED_FROM, POSSIBLY) and not e.get("evidence"):
                issues.append(dict(code="untraceable_dependency", edge=(e["src"], e["dst"], e["type"])))
        for nid, n in self.nodes.items():
            if n["type"] == "answer" and n.get("state") == "value" and not any(e["type"] == SUPPORTED_BY for e in out_by[nid]):
                issues.append(dict(code="orphan_answer", node=nid))
            if n["type"] == "answer" and not any(e["type"] == ANSWERS for e in out_by[nid]):
                issues.append(dict(code="orphan_answer", node=nid, why="no question"))
            if n["type"] == "chunk" and not any(e["type"] == CONTAINS for e in in_by[nid]):
                issues.append(dict(code="orphan_evidence", node=nid))
        # cycles in the derivation subgraph
        adj = defaultdict(list)
        for e in self.edges:
            if e["type"] == DERIVED_FROM and e["src"] in self.nodes and e["dst"] in self.nodes: adj[e["src"]].append(e["dst"])
        color: Dict[str, int] = {}
        def dfs(u) -> bool:
            color[u] = 1
            for v in adj[u]:
                if color.get(v, 0) == 1 or (color.get(v, 0) == 0 and dfs(v)): return True
            color[u] = 2
            return False
        if any(color.get(n, 0) == 0 and dfs(n) for n in list(adj)):
            issues.append(dict(code="cycle", relation=DERIVED_FROM))
        # contradictions must be marked
        facts = defaultdict(list)
        for nid, n in self.nodes.items():
            if n["type"] == "fact": facts[(n["version"], n["key"])].append(nid)
        marked = {frozenset((e["src"], e["dst"])) for e in self.edges if e["type"] == CONTRADICTS}
        sup_dst = {e["dst"] for e in self.edges if e["type"] == SUPERSEDES}
        for (v, k), ids in facts.items():
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = self.nodes[ids[i]], self.nodes[ids[j]]
                    if a["value"] != b["value"] and not a.get("supersedes") and not b.get("supersedes") \
                            and frozenset((ids[i], ids[j])) not in marked:
                        issues.append(dict(code="unmarked_contradiction", facts=(ids[i], ids[j])))
        return issues

    def to_dict(self) -> dict:
        return dict(nodes=self.nodes, edges=self.edges)


def build_knowledge_graph(corpora: dict, extractions: dict, graphs: dict, answers: Optional[dict] = None,
                          questions: Optional[dict] = None, versions: Optional[List[str]] = None) -> KG:
    """corpora/extractions/graphs: {version_id: Corpus / Extraction / DependencyGraph}; answers: {qid: AnswerRecord}."""
    kg, versions = KG(), versions or list(corpora)
    fact_nodes: Dict[tuple, List[str]] = defaultdict(list)          # (version, key) -> fact instance ids
    for v in versions:
        for doc_id in corpora[v].docs:
            kg.add_node(f"doc:{doc_id}", "document")
            kg.add_node(f"docver:{doc_id}@{v}", "docver", version=v, doc_id=doc_id)
        for ch in corpora[v].chunk_list():
            c = kg.add_node(f"chunk:{ch.chunk_id}@{v}", "chunk", version=v, doc_id=ch.doc_id)
            kg.add_edge(f"docver:{ch.doc_id}@{v}", c, CONTAINS)
            facts, _ = extractions[v].per_chunk.get(ch.chunk_id, ([], []))
            for f in facts:
                fid = kg.add_node(f"fact:{f.key}@{v}#{ch.chunk_id}", "fact", version=v, key=f.key, value=f.value,
                                  scope=f.scope, supersedes=f.supersedes, span=f.evidence_span)
                kg.add_edge(c, fid, CONTAINS)
                fact_nodes[(v, f.key)].append(fid)
        g = graphs[v]
        for (s, t), e in g.edges.items():
            if e.status == "rejected": continue
            d = kg.add_node(f"derived:{t}@{v}", "derived", version=v, key=t)
            src_ids = fact_nodes.get((v, s)) or [kg.add_node(f"derived:{s}@{v}", "derived", version=v, key=s)]
            for sid in src_ids:
                kg.add_edge(d, sid, DERIVED_FROM if e.status == "confirmed" else POSSIBLY, evidence=e.evidence_span, method=e.method)
        for (vv, k), ids in fact_nodes.items():                      # contradictions inside one version
            if vv != v: continue
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = kg.nodes[ids[i]], kg.nodes[ids[j]]
                    if a["value"] != b["value"] and not a["supersedes"] and not b["supersedes"]:
                        kg.add_edge(ids[i], ids[j], CONTRADICTS)
    for old, new in zip(versions, versions[1:]):                      # version succession
        for doc_id in corpora[new].docs:
            if doc_id in corpora[old].docs:
                kg.add_edge(f"docver:{doc_id}@{new}", f"docver:{doc_id}@{old}", SUPERSEDES)
        for (v, k), ids in list(fact_nodes.items()):
            if v != new: continue
            for fid in ids:
                if kg.nodes[fid]["supersedes"]:
                    for oid in fact_nodes.get((old, k), []): kg.add_edge(fid, oid, SUPERSEDES)
    for qid, a in (answers or {}).items():
        v = a.version_id
        n = kg.add_node(f"ans:{qid}@{v}", "answer", version=v, state=a.state)
        q = kg.add_node(f"q:{qid}", "question", text=(questions or {}).get(qid, a.query))
        kg.add_edge(n, q, ANSWERS)
        for cid in {c.chunk_id for c in a.citations}:
            kg.add_edge(n, f"chunk:{cid}@{v}", SUPPORTED_BY)
    return kg
