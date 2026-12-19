import os
from .base import Retriever, tokenize  # noqa: F401
from .bm25 import BM25Retriever
from .dense import DenseRetriever
from .hybrid import HybridRetriever
from .reranker import EntityBoostReranker


def build_retriever(name: str, corpus, rerank: bool = False):
    dense_cls = DenseRetriever
    if os.environ.get("REVAWARE_DENSE") == "st":  # pragma: no cover
        from .dense import SentenceTransformerRetriever as dense_cls
    if name == "bm25":
        r = BM25Retriever(corpus)
    elif name == "dense":
        r = dense_cls(corpus)
    elif name == "hybrid":
        r = HybridRetriever(BM25Retriever(corpus), dense_cls(corpus))
    else:
        raise ValueError(name)
    return EntityBoostReranker(r, corpus) if rerank else r
