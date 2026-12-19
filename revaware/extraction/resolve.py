"""Evidence resolution shared by the reader, oracle-evidence mode and the fact index.

Policy (see docs/ANNOTATION_GUIDE.md): scoped statements and unresolved conflicts yield
abstention; an explicit supersession wins; missing evidence yields abstention; derived
values abstain when any dependency abstains.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple
from ..schemas import Citation, Fact, Rule, key_of


@dataclass
class Resolution:
    state: str
    value: Optional[float]
    reason: str
    citations: List[Citation] = field(default_factory=list)
    trace: List[str] = field(default_factory=list)

    def signature(self):
        return (self.state, None if self.value is None else round(float(self.value), 6))


# Phase 4.2 (H2): optional source-authority policy. Default None = the original behaviour (all sources equally authoritative; conflict -> abstain).
# When set, rank(fact) -> int; only the highest-ranked sources are considered, so a lower-ranked "supersedes" claim cannot override them.
import contextlib
_AUTH = [None]


@contextlib.contextmanager
def authority_policy(rank):
    prev, _AUTH[0] = _AUTH[0], rank
    try: yield
    finally: _AUTH[0] = prev


def doc_prefix_rank(official=("official",), default=1):
    """rank 2 for chunks whose document id starts with an 'official' prefix, else `default` (community / unknown)."""
    return lambda f: 2 if f.chunk_id.split("#")[0].startswith(tuple(official)) else default


def resolve_facts(facts: List[Fact]) -> Tuple[str, Optional[float], str, List[Fact]]:
    if _AUTH[0] is not None and len({_AUTH[0](f) for f in facts}) > 1:
        top = max(_AUTH[0](f) for f in facts); facts = [f for f in facts if _AUTH[0](f) == top]
        if len({f.value for f in facts}) == 1 and not any(f.scope for f in facts):
            return "value", facts[0].value, "authority", [facts[0]]
    if any(f.scope for f in facts):
        return "abstain", None, "scope", facts
    vals = {f.value for f in facts}
    if len(vals) == 1:
        return "value", facts[0].value, "direct", [facts[0]]
    sup = [f for f in facts if f.supersedes]
    if sup and len({f.value for f in sup}) == 1:
        return "value", sup[0].value, "direct_superseded", sup[:1]
    return "abstain", None, "conflict", facts


def pick_rule(rules: List[Rule]) -> Optional[Rule]:
    uniq = {}
    for r in rules:
        uniq.setdefault(r.signature(), r)
    if len(uniq) == 1:
        return next(iter(uniq.values()))
    sup = [r for r in uniq.values() if r.supersedes]
    return sup[0] if len(sup) == 1 else None


Provider = Callable[[str, str], Tuple[List[Fact], List[Rule]]]


def resolve(entity: str, relation: str, provider: Provider, _stack: tuple = ()) -> Resolution:
    key = key_of(entity, relation)
    if key in _stack:
        return Resolution("abstain", None, "cycle")
    facts, rules = provider(entity, relation)
    if facts:
        st, val, reason, used = resolve_facts(facts)
        cits = [Citation(f.chunk_id, f.version_id, f.evidence_span) for f in used]
        return Resolution(st, val, reason, cits, [f.chunk_id for f in facts])
    if rules:
        rule = pick_rule(rules)
        if rule is None:
            return Resolution("abstain", None, "conflicting_rules", [], [r.chunk_id for r in rules])
        cit = [Citation(rule.chunk_id, rule.version_id, rule.evidence_span)]
        trace = [rule.chunk_id]
        vals = []
        for o in rule.operands:
            sub = resolve(o, relation, provider, _stack + (key,))
            trace += sub.trace
            if sub.state != "value":
                return Resolution("abstain", None, f"dependency:{o}:{sub.reason}", cit, trace)
            vals.append(sub.value)
        v = float(sum(vals)) if rule.op == "sum" else float(min(vals))
        return Resolution("value", v, "derived", cit, trace)
    return Resolution("abstain", None, "insufficient_evidence")
