"""Dense retrieval. Default = LSA (TF-IDF + truncated SVD; numpy only, deterministic, offline).
Set REVAWARE_DENSE=st to use sentence-transformers instead (not exercised offline)."""
from __future__ import annotations
import math
from collections import Counter

import numpy as np

from .base import Retriever, tokenize


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, corpus, dim: int = 32):
        super().__init__(corpus)
        docs = [tokenize(c.text) for c in self.chunks]
        self.vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
        n, v = len(docs), max(1, len(self.vocab))
        self.empty = n == 0 or not self.vocab                      # nothing to embed: every score is 0 instead of a crash
        if self.empty:
            self.D = np.zeros((n, 1)); self.Vt = np.zeros((1, v)); self.idf = np.ones(v); return
        X = np.zeros((n, v))
        for i, d in enumerate(docs):
            for w, f in Counter(d).items():
                X[i, self.vocab[w]] = 1 + math.log(f)
        df = (X > 0).sum(0)
        self.idf = np.log((1 + n) / (1 + df)) + 1
        U, S, Vt = np.linalg.svd(X * self.idf, full_matrices=False)
        r = max(1, min(dim, len(S)))
        self.Vt = Vt[:r]
        D = U[:, :r] * S[:r]
        self.D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)

    def _q(self, query):
        q = np.zeros(len(self.vocab))
        for w, f in Counter(tokenize(query)).items():
            if w in self.vocab:
                q[self.vocab[w]] = (1 + math.log(f)) * self.idf[self.vocab[w]]
        z = self.Vt @ q
        return z / (np.linalg.norm(z) + 1e-12)

    def scores(self, query):
        if self.empty: return [0.0] * len(self.chunks)
        return list(self.D @ self._q(query))


class SentenceTransformerRetriever(Retriever):  # pragma: no cover - optional dependency
    name = "dense"

    def __init__(self, corpus, model: str = "all-MiniLM-L6-v2"):
        super().__init__(corpus)
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)
        self.D = self.model.encode([c.text for c in self.chunks], normalize_embeddings=True)

    def scores(self, query):
        return list(self.D @ self.model.encode([query], normalize_embeddings=True)[0])


# Accurate name: the default "dense" retriever is latent semantic analysis (TF-IDF + truncated SVD), NOT a pretrained
# neural embedding model. Result tables keep the key "dense" for continuity with earlier outputs.
LSARetriever = DenseRetriever
