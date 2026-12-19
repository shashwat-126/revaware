from __future__ import annotations
import dataclasses
from collections import defaultdict
from typing import Dict, List, Tuple
from ..cost import CostMeter, approx_tokens
from ..ingestion.version_store import Corpus
from ..revisions.change_detection import ChunkDiff
from ..schemas import Fact, Rule
from .pipeline import Extractor, Extraction
from .resolve import resolve, Resolution


class FactIndex:
    """Incrementally maintained evidence-grounded fact store (built once at ingestion)."""
    def __init__(self, version_id: str, per_chunk: Dict[str, Tuple[List[Fact], List[Rule]]]):
        self.version_id = version_id
        self.per_chunk = per_chunk
        self.facts_by_key: Dict[str, List[Fact]] = defaultdict(list)
        self.rules_by_key: Dict[str, List[Rule]] = defaultdict(list)
        for f, r in per_chunk.values():
            for x in f: self.facts_by_key[x.key].append(x)
            for x in r: self.rules_by_key[x.key].append(x)

    @classmethod
    def build(cls, corpus: Corpus, extractor: Extractor) -> "FactIndex":
        ex = extractor.corpus(corpus)
        return cls(corpus.version_id, ex.per_chunk)

    def updated(self, new_corpus: Corpus, extractor: Extractor, diff: ChunkDiff,
                cost: CostMeter | None = None, count_cost: bool = True) -> "FactIndex":
        """Reuse extractions of unchanged chunks; re-extract only added/modified ones."""
        reuse = {n: o for o, n in diff.unchanged}
        per = {}
        for ch in new_corpus.chunk_list():
            if ch.chunk_id in reuse and reuse[ch.chunk_id] in self.per_chunk:
                f, r = self.per_chunk[reuse[ch.chunk_id]]
                per[ch.chunk_id] = ([dataclasses.replace(x, chunk_id=ch.chunk_id, version_id=ch.version_id) for x in f],
                                    [dataclasses.replace(x, chunk_id=ch.chunk_id, version_id=ch.version_id) for x in r])
            else:
                per[ch.chunk_id] = extractor.chunk(ch)
                if cost is not None and count_cost and extractor.level == "broad":
                    cost.add_extraction(approx_tokens(ch.text) + 60)
        return FactIndex(new_corpus.version_id, per)

    def provider(self, entity: str, relation: str):
        k = f"{entity}|{relation}"
        return self.facts_by_key.get(k, []), self.rules_by_key.get(k, [])

    def evaluate(self, entity: str, relation: str) -> Resolution:
        return resolve(entity, relation, self.provider)
