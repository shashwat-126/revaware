"""Split hygiene (plan 7.1): scenario-level splits, leakage detection and an append-only 'test is run once per system' ledger."""
from __future__ import annotations
import hashlib, json, os, time
from typing import Dict, Iterable, List

from ..ingestion.version_store import Corpus

SPLITS = ("dev", "val", "calib", "test", "heldout")   # calib = threshold/risk-model fitting split used by the synthetic data
TEST_LIKE = ("test", "heldout")      # never tuned on; evaluated once per frozen system


def _paras(sc) -> set:
    return {c.text for v in ("v1", "v2") for c in Corpus.from_docs(v, sc.documents[v]).chunk_list()}


def check_splits(scenarios: Iterable, overlap_threshold: float = 0.5) -> Dict:
    scs = list(scenarios); issues: List[str] = []; ids: Dict[str, str] = {}
    for s in scs:
        if s.split not in SPLITS: issues.append(f"bad_split:{s.scenario_id}:{s.split}")
        if s.scenario_id in ids: issues.append(f"duplicate_scenario_id:{s.scenario_id}")
        ids[s.scenario_id] = s.split
    paras = {s.scenario_id: _paras(s) for s in scs}
    for i, a in enumerate(scs):
        for b in scs[i + 1:]:
            if a.split == b.split: continue
            inter = paras[a.scenario_id] & paras[b.scenario_id]
            frac = len(inter) / max(min(len(paras[a.scenario_id]), len(paras[b.scenario_id])), 1)
            if frac >= overlap_threshold:
                issues.append(f"leakage:{a.scenario_id}({a.split}) shares {frac:.0%} of its paragraphs with {b.scenario_id}({b.split})")
    counts = {sp: sum(1 for s in scs if s.split == sp) for sp in SPLITS}
    return dict(ok=not issues, counts=counts, issues=issues)


def data_hash(scenarios: Iterable) -> str:
    h = hashlib.sha256()
    for s in sorted(scenarios, key=lambda x: x.scenario_id): h.update(json.dumps(s.raw, sort_keys=True).encode())
    return h.hexdigest()[:16]


class EvalLedger:
    """Append-only record of evaluations. A second TEST run of the same system id is refused unless forced (and the force is recorded)."""
    def __init__(self, path: str):
        self.path, self.entries = path, []
        if os.path.exists(path): self.entries = json.load(open(path))

    def has_run(self, split: str, system_id: str) -> bool:
        return any(e["split"] == split and e["system_id"] == system_id for e in self.entries)

    def guard(self, split: str, system_id: str, force: bool = False) -> None:
        if split in TEST_LIKE and self.has_run(split, system_id) and not force:
            raise PermissionError(f"{split} split already evaluated for system {system_id}; change the system id (new frozen version) or pass force=True")

    def record(self, split: str, system_id: str, dataset_hash: str, note: str = "", forced: bool = False) -> None:
        self.entries.append(dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), split=split, system_id=system_id, dataset_hash=dataset_hash, note=note, forced=forced))
        tmp = self.path + ".tmp"
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        json.dump(self.entries, open(tmp, "w"), indent=1); os.replace(tmp, self.path)
