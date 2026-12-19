from __future__ import annotations

from .base import Retriever


class HybridRetriever(Retriever):
    """Reciprocal-rank fusion of a lexical and a dense retriever."""
    name = "hybrid"

    def __init__(self, lexical, dense, rrf_k: int = 60):
        super().__init__(lexical.corpus)
        self.lexical, self.dense, self.rrf_k = lexical, dense, rrf_k

    def scores(self, query):
        fused = {c.chunk_id: 0.0 for c in self.chunks}
        n = len(self.chunks)
        for r in (self.lexical, self.dense):
            for rank, (cid, _) in enumerate(r.search(query, k=n)):
                fused[cid] += 1.0 / (self.rrf_k + rank + 1)
        return [fused[c.chunk_id] for c in self.chunks]
