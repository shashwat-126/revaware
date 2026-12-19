from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from ..ingestion.version_store import Corpus
from ..schemas import Chunk, Fact, Rule
from .fact_extractor import FactExtractor
from .dependency_extractor import RuleParser
from .llm_extractor import LLMExtractor, numbers_in, value_attached
from .lexicon import RELATIONS as _REL
from .robust import mentions
from .fact_extractor import sentences


@dataclass
class Extraction:
    facts: List[Fact] = field(default_factory=list)
    rules: List[Rule] = field(default_factory=list)
    per_chunk: Dict[str, Tuple[List[Fact], List[Rule]]] = field(default_factory=dict)


class Extractor:
    """Facts + rules at a given level, memoised per (version, chunk, hash)."""
    def __init__(self, level: str = "basic", llm=None):
        """level: basic | broad | robust (rules) | llm (model only) | hybrid (robust rules, model only on sentences the rules missed)."""
        self.level = level
        base = "robust" if level in ("llm", "hybrid") else level
        self.fx, self.rp = FactExtractor(base), RuleParser(base)
        if level in ("llm", "hybrid"):
            if llm is None: raise ValueError(f"level={level!r} needs an LLM client")
            self.llm = LLMExtractor(llm)
        self._memo: Dict[tuple, Tuple[List[Fact], List[Rule]]] = {}

    def chunk(self, ch: Chunk) -> Tuple[List[Fact], List[Rule]]:
        k = (ch.version_id, ch.chunk_id, ch.content_hash)
        if k not in self._memo:
            if self.level == "llm":
                self._memo[k] = self.llm.extract(ch.text, ch)
            else:
                f, r = self.fx.extract_chunk(ch), self.rp.extract_chunk(ch)
                if self.level == "hybrid":
                    spans = {x.evidence_span for x in f} | {x.evidence_span for x in r}
                    # Phase 2: candidate = uncovered sentence with an entity AND (a number, digits or spelled out [fact] OR >= 2 entities [rule: derivation sentences carry no number])
                    # Phase 2 (dev finding): the old test needed >= 2 capitalised words, so lowercase or one-capital entity names ("Eye exam", "climbing wall") were never sent to the model.
                    # A candidate is now any uncovered sentence with a number attached to a lexicon unit (any relation), or a rule-like sentence with >= 2 entities.
                    unit_number = lambda s: any(value_attached(s, v, r) for v in numbers_in(s) for r in _REL)
                    cand = lambda s: unit_number(s) or (bool(mentions(s)) and len(mentions(s)) >= 2 and bool(numbers_in(s)) is False)
                    miss = [s for s in sentences(ch.text) if cand(s) and s.rstrip(".") not in spans]
                    if miss:                                   # only the unresolved sentences go to the model
                        lf, lr = self.llm.extract("\n".join(miss), ch)
                        f, r = f + lf, r + lr
                self._memo[k] = (f, r)
        return self._memo[k]

    def corpus(self, corpus: Corpus) -> Extraction:
        ex = Extraction()
        for ch in corpus.chunk_list():
            f, r = self.chunk(ch)
            ex.per_chunk[ch.chunk_id] = (f, r)
            ex.facts += f
            ex.rules += r
        return ex
