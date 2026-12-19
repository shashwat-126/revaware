from __future__ import annotations
import json, os
from typing import Dict, Optional
from ..schemas import AnswerRecord, Citation


class AnswerStore:
    """Versioned answer repository with revision history (JSON persisted)."""
    def __init__(self, path: Optional[str] = None):
        self.path, self.records = path, {}
        if path and os.path.exists(path):
            self.load()

    def put(self, rec: AnswerRecord, decision: Optional[dict] = None) -> None:
        old = self.records.get(rec.qid)
        if old is not None:
            rec.history = old.history + [{"version": old.version_id, "state": old.state, "value": old.value,
                                          "decision": decision}]
        self.records[rec.qid] = rec

    def get(self, qid: str) -> AnswerRecord:
        return self.records[qid]

    def save(self, path: Optional[str] = None) -> None:
        p = path or self.path
        json.dump({q: r.to_dict() for q, r in self.records.items()}, open(p, "w"), indent=1)

    def load(self) -> None:
        for q, d in json.load(open(self.path)).items():
            d["citations"] = [Citation(**c) for c in d.get("citations", [])]
            self.records[q] = AnswerRecord(**d)
