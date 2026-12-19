"""Scenario loading, schema validation and the gold-annotation schema."""
from __future__ import annotations
import glob, json, os
from dataclasses import dataclass
from typing import Dict, List

REQUIRED = ["scenario_id", "domain", "split", "revision_types", "documents", "gold_facts",
            "gold_rules", "gold_edges", "queries", "annotation"]
QUERY_REQUIRED = ["qid", "text", "key", "category", "depth", "old", "new", "gold_impact", "dependency_impacted"]


@dataclass
class Scenario:
    raw: dict

    def __getattr__(self, k):
        try: return self.__dict__["raw"][k]
        except KeyError as e: raise AttributeError(k) from e


def validate_scenario(d: dict) -> List[str]:
    errs = [f"missing:{k}" for k in REQUIRED if k not in d]
    if errs: return errs
    for v in ("v1", "v2"):
        if v not in d["documents"]: errs.append(f"missing_documents:{v}")
    for q in d["queries"]:
        errs += [f"query {q.get('qid')} missing:{k}" for k in QUERY_REQUIRED if k not in q]
        if q.get("gold_impact") not in ("affected", "unaffected"): errs.append(f"bad_impact:{q.get('qid')}")
        for side in ("old", "new"):
            if q.get(side, {}).get("state") not in ("value", "abstain"): errs.append(f"bad_state:{q.get('qid')}:{side}")
    for v, edges in d["gold_edges"].items():
        for e in edges:
            if "source" not in e or "target" not in e: errs.append("bad_edge")
    return errs


def load_scenarios(path: str, limits: dict | None = None) -> List[Scenario]:
    files = sorted(glob.glob(os.path.join(path, "*.json"))) if os.path.isdir(path) else [path]
    out = []
    for f in files:
        d = json.load(open(f))
        for item in (d if isinstance(d, list) else [d]):
            errs = validate_scenario(item)
            if errs: raise ValueError(f"{f}: {errs[:3]}")
            from .validation.inputs import check_limits          # size/NUL/type limits (Phase 9); raises ValueError subclass-compatible message
            errs = check_limits(item, limits)
            if errs: raise ValueError(f"{f}: {errs[:3]}")
            out.append(Scenario(item))
    return out


def save_scenarios(scs: List[dict], path: str) -> None:
    os.makedirs(path, exist_ok=True)
    for s in scs:
        json.dump(s, open(os.path.join(path, f"{s['scenario_id']}.json"), "w"), indent=1)
