from __future__ import annotations
import math
from collections import Counter

from .base import Retriever, tokenize


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, corpus, k1: float = 1.5, b: float = 0.75):
        super().__init__(corpus)
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(c.text)) for c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 1.0
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def scores(self, query):
        q = tokenize(query)
        out = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            out.append(s)
        return out
