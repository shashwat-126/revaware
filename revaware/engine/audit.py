"""Auditable decision records, dependency-path extraction and final-status classification (plan 6.3, 6.7)."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from ..schemas import AnswerRecord
from ..validation.evidence_validator import validate_citations

VALID, UNVERIFIED, NEEDS_REVIEW, ABSTAINED = "valid", "unverified", "needs_review", "abstained"


@dataclass
class AuditRecord:
    qid: str
    from_version: str
    to_version: str
    detected_changes: dict = field(default_factory=dict)       # chunk diff summary + changed fact/rule keys relevant to this answer
    dependency_paths: List[dict] = field(default_factory=list)  # changed key -> ... -> answer key, with edge statuses
    impact: str = ""                                            # affected | uncertain | unaffected
    uncertainty_signals: dict = field(default_factory=dict)
    action_planned: str = ""
    action_taken: str = ""                                      # may differ (e.g. retain escalated to revalidate)
    reasons: List[str] = field(default_factory=list)
    validation: dict = field(default_factory=dict)              # evidence checked + result
    previous: dict = field(default_factory=dict)
    new: dict = field(default_factory=dict)
    final_status: str = ""
    error: Optional[str] = None
    attempts: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


def _path(g, src: str, dst: str) -> Optional[List[str]]:
    prev, q = {src: None}, deque([src])
    while q:
        x = q.popleft()
        if x == dst:
            out = []
            while x is not None:
                out.append(x); x = prev[x]
            return out[::-1]
        for c in g.children.get(x, ()):
            if c not in prev:
                prev[c] = x; q.append(c)
    return None


def dependency_paths(ctx, key: str, limit: int = 6) -> List[dict]:
    """Paths from every changed key in the answer's old/new ancestry to the answer key; flags non-confirmed edges."""
    if "|" not in key:
        return []
    changed = set(ctx.gdiff.changed_keys) | set(ctx.gdiff.rule_changed)
    out = []
    for name, g in (("old", ctx.old_graph), ("new", ctx.new_graph)):
        for k in sorted((g.ancestors(key) | {key}) & changed):
            p = _path(g, k, key)
            if p:
                weak = [f"{a}->{b}:{getattr(g.edges[(a, b)], 'status', 'confirmed')}" for a, b in zip(p, p[1:])
                        if getattr(g.edges[(a, b)], "status", "confirmed") != "confirmed"]
                out.append(dict(graph=name, changed_key=k, path=p, non_confirmed_edges=weak))
    return out[:limit]


def final_status(rec: AnswerRecord, new_corpus) -> tuple:
    """Never 'valid' unless the answer is a value with citations that still hold in the current corpus."""
    if rec.generation_failed:
        return UNVERIFIED, {"checked": [], "ok": False, "why": "generation_failed"}
    if rec.state == "abstain":
        why = rec.reason or ""
        st = NEEDS_REVIEW if ("conflict" in why or why == "unparsed_query") else ABSTAINED
        return st, {"checked": [], "ok": True, "why": f"abstain:{why}"}
    ok, bad = validate_citations(rec.citations, new_corpus)
    if not rec.citations:
        return NEEDS_REVIEW, {"checked": [], "ok": False, "why": "value_without_citations"}
    return (VALID if ok else NEEDS_REVIEW), {"checked": [c.chunk_id for c in rec.citations], "ok": ok, "invalid": bad}
