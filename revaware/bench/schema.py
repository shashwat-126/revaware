"""Item format (JSON, one file per scenario).  Deliberately free of this project's extractor vocabulary so that any
system - or a human - can be scored on it.

{ "bench_version": "revimpact-0.1",
  "scenario_id": str, "domain": str, "split": "dev|val|test|heldout|...",
  "documents": {"v1": {doc_name: text}, "v2": {doc_name: text}},
  "questions": [ {"qid": str, "text": str,
                  "stored_answer_v1": {"state": "value|abstain", "value": number|null, "text": str|null},
                  "impact_label": "affected|unaffected|ambiguous|null",      # adjudicated label (null = not yet labelled)
                  "labels": {annotator_id: label},                           # raw independent labels
                  "label_source": "ai_drafted|human_single|human_adjudicated|unlabelled",
                  "new_answer": {...}|null } ],                              # optional gold new answer (free form)
  "provenance": {"origin": "synthetic|authored|mined", "annotators": [..], "adjudicated": bool, "source": {...}} }
"""
from __future__ import annotations
import glob, json, os
from typing import List

BENCH_VERSION = "revimpact-0.1"
LABELS = ("affected", "unaffected", "ambiguous")
SOURCES = ("ai_drafted", "human_single", "human_adjudicated", "unlabelled")


def validate_item(d: dict) -> List[str]:
    e = []
    for k in ("bench_version", "scenario_id", "domain", "split", "documents", "questions", "provenance"):
        if k not in d: e.append(f"missing:{k}")
    if e: return e
    for v in ("v1", "v2"):
        docs = d["documents"].get(v)
        if not isinstance(docs, dict) or not docs or not all(isinstance(t, str) and t.strip() for t in docs.values()):
            e.append(f"bad_documents:{v}")
    seen = set()
    for q in d["questions"]:
        for k in ("qid", "text", "stored_answer_v1", "impact_label", "labels", "label_source"):
            if k not in q: e.append(f"question {q.get('qid')} missing:{k}")
        if q.get("qid") in seen: e.append(f"duplicate_qid:{q.get('qid')}")
        seen.add(q.get("qid"))
        if q.get("impact_label") not in LABELS + (None,): e.append(f"bad_label:{q.get('qid')}")
        if q.get("label_source") not in SOURCES: e.append(f"bad_label_source:{q.get('qid')}")
        for a, lab in (q.get("labels") or {}).items():
            if lab not in LABELS: e.append(f"bad_raw_label:{q.get('qid')}:{a}")
        if q.get("impact_label") is not None and q.get("label_source") == "unlabelled": e.append(f"label_without_source:{q.get('qid')}")
    return e


def load_bench(path: str) -> List[dict]:
    items = []
    for f in sorted(glob.glob(os.path.join(path, "*.json"))):
        if os.path.basename(f) == "manifest.json": continue
        d = json.load(open(f))
        errs = validate_item(d)
        if errs: raise ValueError(f"{f}: {errs[:3]}")
        items.append(d)
    return items


def save_bench(items: List[dict], path: str) -> None:
    os.makedirs(path, exist_ok=True)
    for d in items:
        errs = validate_item(d)
        if errs: raise ValueError(f"{d.get('scenario_id')}: {errs[:3]}")
        json.dump(d, open(os.path.join(path, f"{d['scenario_id']}.json"), "w"), indent=1)
