from __future__ import annotations
import re
from typing import List, Tuple

_STOP = {"the", "of", "a", "an", "is", "in", "to", "and", "for", "what", "its", "are", "by", "on", "at", "as"}


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class Retriever:
    name = "base"

    def __init__(self, corpus):
        self.corpus = corpus
        self.chunks = corpus.chunk_list()

    def scores(self, query: str) -> List[float]:
        raise NotImplementedError

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], self.chunks[i].chunk_id))
        return [(self.chunks[i].chunk_id, float(sc[i])) for i in order[:k] if sc[i] > 1e-9]
