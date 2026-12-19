from __future__ import annotations
import re

from ..extraction.lexicon import ENT
from .base import Retriever

_ENT_RX = re.compile(ENT)


class EntityBoostReranker(Retriever):
    """Second stage: boost chunks containing the full capitalised entity phrase named in the query."""
    def __init__(self, base: Retriever, corpus, pool_mult: int = 4, boost: float = 1.0):
        super().__init__(corpus)
        self.base, self.pool_mult, self.boost = base, pool_mult, boost
        self.name = base.name + "+rerank"
        self._text = {c.chunk_id: c.text for c in self.chunks}

    def search(self, query: str, k: int = 5):
        ents = [m.group(0) for m in _ENT_RX.finditer(query) if " " in m.group(0) or m.start() > 0]
        hits = self.base.search(query, k=k * self.pool_mult)
        top = max((s for _, s in hits), default=1.0) or 1.0
        def score(h):
            cid, s = h
            bonus = sum(1 for e in ents if e in self._text[cid])
            heading = sum(1 for e in ents if self._text[cid].startswith("## " + e))
            return s / top + self.boost * (bonus + heading)
        ranked = sorted(hits, key=lambda h: (-score(h), h[0]))
        return [(cid, score((cid, s))) for cid, s in ranked[:k]]
