from __future__ import annotations
from typing import List

from ..schemas import Chunk, Rule
from .fact_extractor import sentences
from .lexicon import rule_patterns, split_list
from .robust import robust_rule


class RuleParser:
    """Derivation rules ('total X of T is the sum of ...') -> Rule(op, operands)."""
    def __init__(self, level: str = "basic"):
        self.level = level
        self.patterns = rule_patterns("broad" if level == "robust" else level)

    def extract_chunk(self, ch: Chunk) -> List[Rule]:
        out: List[Rule] = []
        for s in sentences(ch.text):
            body = s.rstrip(".")
            for op, form, rx in self.patterns:
                m = rx.match(body)
                if m:
                    out.append(Rule(m.group("t"), m.group("r"), op, split_list(m.group("ops")), form,
                                    ch.chunk_id, ch.version_id, body))
                    break
            else:
                if self.level == "robust":
                    r = robust_rule(body, ch)
                    if r: out.append(r)
        return out
