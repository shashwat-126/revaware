from __future__ import annotations
import json
import time
from collections import OrderedDict
from typing import Dict, List, Optional

from ..schemas import Chunk
from .chunking import chunk_text


class Corpus:
    """One immutable version of a document collection."""
    def __init__(self, version_id: str, docs: Dict[str, str], timestamp: Optional[float] = None):
        self.version_id = version_id
        self.docs = dict(docs)
        self.timestamp = timestamp
        self.chunks: "OrderedDict[str, Chunk]" = OrderedDict()
        for doc_id in sorted(self.docs):
            for c in chunk_text(doc_id, version_id, self.docs[doc_id]):
                self.chunks[c.chunk_id] = c

    @classmethod
    def from_docs(cls, version_id, docs, timestamp=None):
        return cls(version_id, docs, timestamp)

    def chunk_list(self) -> List[Chunk]:
        return list(self.chunks.values())

    def __len__(self):
        return len(self.chunks)


class VersionStore:
    def __init__(self):
        self.versions: "OrderedDict[str, Corpus]" = OrderedDict()

    def add_version(self, version_id: str, docs: Dict[str, str], timestamp: Optional[float] = None) -> Corpus:
        if version_id in self.versions:
            raise ValueError(f"version {version_id} is immutable and already exists")
        c = Corpus(version_id, docs, timestamp if timestamp is not None else time.time())
        self.versions[version_id] = c
        return c

    def get(self, version_id: str) -> Corpus:
        return self.versions[version_id]

    @property
    def latest(self) -> Corpus:
        return next(reversed(self.versions.values()))

    def previous(self, version_id: str) -> Optional[Corpus]:
        ids = list(self.versions)
        i = ids.index(version_id)
        return self.versions[ids[i - 1]] if i > 0 else None

    def save(self, path: str) -> None:
        json.dump({v: {"docs": c.docs, "timestamp": c.timestamp} for v, c in self.versions.items()},
                  open(path, "w"), indent=1)

    @classmethod
    def load(cls, path: str) -> "VersionStore":
        s = cls()
        for v, d in json.load(open(path)).items():
            s.add_version(v, d["docs"], d.get("timestamp"))
        return s
