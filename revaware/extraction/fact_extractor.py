"""Regex fact extraction. level='basic' is template-bound (no scope detection); 'broad' adds paraphrase
forms and scope detection (stand-in for a structured/LLM extractor, evaluated against the basic one)."""
from __future__ import annotations
import re
from typing import List

from ..schemas import Chunk, Fact
from .lexicon import RELATIONS, SCOPE_RX, SUPERSEDE_RX, fact_patterns
from .robust import robust_facts, mentions

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def sentences(text: str) -> List[str]:
    out: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out += [s.strip() for s in _SPLIT.split(line) if s.strip()]
    return out


def nxt_s(sents, i):
    return sents[i + 1] if i + 1 < len(sents) else ""


class FactExtractor:
    def __init__(self, level: str = "basic"):
        self.level = level
        self.patterns = fact_patterns("broad" if level == "robust" else level)

    def extract_chunk(self, ch: Chunk) -> List[Fact]:
        out: List[Fact] = []
        sents = sentences(ch.text)
        for i, s in enumerate(sents):
            body = s.rstrip(".")
            matched = False
            for rel, rx in self.patterns:
                m = rx.match(body)
                if not m:
                    continue
                nxt = sents[i + 1] if i + 1 < len(sents) else ""
                sup = bool(SUPERSEDE_RX.search(body) or (nxt.startswith("This ") and SUPERSEDE_RX.search(nxt)))
                scope = None
                if self.level in ("broad", "robust"):
                    sm = SCOPE_RX.search(body, m.end())
                    scope = sm.group("scope").strip() if sm else None
                out.append(Fact(m.group("e"), rel, float(m.group("v").replace(",", "")), RELATIONS[rel]["unit"], scope, sup,
                                ch.chunk_id, ch.version_id, body, self.level))
                matched = True
                break
            if self.level == "robust" and not matched:
                prev = None
                for j in range(i - 1, -1, -1):
                    ms = mentions(sents[j])
                    if ms: prev = ms[-1][2]; break
                out += robust_facts(body, ch, prev, nxt_s(sents, i))
        return out
