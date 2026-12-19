"""Core records shared across the pipeline (restored to match the existing modules' usage)."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


def key_of(entity: str, relation: str) -> str:
    return f"{entity}|{relation}"


def split_key(key: str) -> Tuple[str, str]:
    e, r = key.split("|", 1)
    return e, r


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    version_id: str
    text: str
    content_hash: str


@dataclass
class Fact:
    entity: str
    relation: str
    value: float
    unit: str
    scope: Optional[str]
    supersedes: bool
    chunk_id: str
    version_id: str
    evidence_span: str
    method: str = ""                      # which extractor produced it
    confidence: Optional[float] = None    # stays None until a score has a defined, evaluated meaning

    @property
    def key(self) -> str:
        return key_of(self.entity, self.relation)


@dataclass
class Rule:
    target_entity: str
    relation: str
    op: str                     # "sum" | "min"
    operands: List[str]
    form: str                   # "basic" | "broad" surface form that matched
    chunk_id: str
    version_id: str
    evidence_span: str
    supersedes: bool = False

    @property
    def key(self) -> str:
        return key_of(self.target_entity, self.relation)

    def signature(self) -> tuple:
        return (self.op, tuple(sorted(self.operands)))


@dataclass
class Citation:
    chunk_id: str
    version_id: str
    span: str


@dataclass
class Edge:
    source: str
    target: str
    kind: str = ""
    evidence_span: str = ""
    method: str = ""
    status: str = "confirmed"      # confirmed | uncertain | rejected  (uncertain = possible dependency, advisory)
    version_id: str = ""


@dataclass
class AnswerRecord:
    qid: str
    query: str
    key: str
    state: str                  # "value" | "abstain"
    value: Optional[float]
    reason: str
    claims: List[str] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)
    trace: List[str] = field(default_factory=list)
    version_id: str = ""
    validity: str = "valid"
    generation_config: Dict[str, Any] = field(default_factory=dict)
    last_validated: str = ""
    generation_failed: bool = False
    history: List[dict] = field(default_factory=list)

    def signature(self):
        return (self.state, None if self.value is None else round(float(self.value), 6))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Decision:
    qid: str
    impact: str                 # affected | uncertain | unaffected
    action: str                 # recompute | revalidate | retain
    reasons: List[str] = field(default_factory=list)
    signals: Dict[str, Any] = field(default_factory=dict)
    risk: Optional[float] = None
    outcome: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
