from __future__ import annotations
import json
from typing import Dict, Iterable
from ..schemas import Decision


class DecisionLog:
    def __init__(self):
        self.rows = []

    def add(self, scenario_id: str, method: str, d: Decision, extra: dict | None = None):
        r = {"scenario_id": scenario_id, "method": method, **d.to_dict()}
        if extra: r.update(extra)
        self.rows.append(r)

    def write(self, path: str):
        with open(path, "w") as f:
            for r in self.rows: f.write(json.dumps(r, default=str) + "\n")
