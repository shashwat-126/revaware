"""Independent annotation workflow: blind sheets -> agreement (with independence checks) -> adjudication."""
from __future__ import annotations
import csv, hashlib, os
from typing import Dict, List, Tuple

from ..evaluation.agreement import cohen_kappa, interpret_kappa, percent_agreement
from .schema import LABELS
from .submission import changed_lines

COLS = ["annotator", "scenario_id", "qid", "question", "stored_answer_v1", "changed_lines", "label", "new_answer_text", "confidence_1to3", "notes"]


def export_sheet(items: List[dict], path: str, annotator: str, only_unadjudicated: bool = True) -> int:
    n = 0
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, COLS); w.writeheader()
        for it in items:
            ch = " || ".join(changed_lines(it, 10))
            for q in it["questions"]:
                if only_unadjudicated and q["label_source"] == "human_adjudicated": continue
                sa = q["stored_answer_v1"]
                w.writerow(dict(annotator=annotator, scenario_id=it["scenario_id"], qid=q["qid"], question=q["text"],
                                stored_answer_v1=sa.get("text") or (sa.get("value") if sa.get("state") == "value" else "abstained"),
                                changed_lines=ch, label="", new_answer_text="", confidence_1to3="", notes=""))
                n += 1
    return n


def read_sheet(path: str) -> Dict[Tuple[str, str], dict]:
    out = {}
    for r in csv.DictReader(open(path, newline="")):
        lab = (r.get("label") or "").strip().lower()
        if lab and lab not in LABELS:
            raise ValueError(f"{path}: bad label {lab!r} for {r['scenario_id']}/{r['qid']} (use {'/'.join(LABELS)})")
        out[(r["scenario_id"], r["qid"])] = dict(label=lab or None, annotator=r.get("annotator", ""), notes=r.get("notes", ""))
    return out


def agreement(path_a: str, path_b: str) -> dict:
    a, b = read_sheet(path_a), read_sheet(path_b)
    keys = sorted(k for k in a if k in b and a[k]["label"] and b[k]["label"])
    la, lb = [a[k]["label"] for k in keys], [b[k]["label"] for k in keys]
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    warn = []
    if sha(path_a) == sha(path_b): warn.append("INVALID: the two sheets are byte-identical - independence is not demonstrated.")
    if len(keys) >= 20 and la == lb: warn.append("SUSPICIOUS: 100% identical labels. Check that annotators worked independently and without access to the gold.")
    if len(keys) and "ambiguous" not in set(la) | set(lb): warn.append("Neither annotator used 'ambiguous'; the uncertain class is untested.")
    if a and b and {x["annotator"] for x in a.values()} & {x["annotator"] for x in b.values()}: warn.append("Both sheets carry the same annotator id.")
    out = dict(n_compared=len(keys), n_unlabelled_a=sum(v["label"] is None for v in a.values()), n_unlabelled_b=sum(v["label"] is None for v in b.values()),
               warnings=warn, disagreements=[dict(scenario_id=k[0], qid=k[1], a=a[k]["label"], b=b[k]["label"]) for k in keys if a[k]["label"] != b[k]["label"]])
    if keys:
        k = cohen_kappa(la, lb)
        out.update(percent_agreement=percent_agreement(la, lb), cohen_kappa=k, kappa_reading=interpret_kappa(k), labels_used=sorted(set(la) | set(lb)))
    return out


def adjudicate(items: List[dict], path_a: str, path_b: str, path_adj: str | None = None) -> Tuple[List[dict], dict]:
    """Agreed label -> final.  Disagreement -> the adjudicator sheet decides; if absent the item stays unlabelled (never guessed)."""
    a, b = read_sheet(path_a), read_sheet(path_b)
    adj = read_sheet(path_adj) if path_adj else {}
    ida = next(iter(a.values()))["annotator"] if a else "A"; idb = next(iter(b.values()))["annotator"] if b else "B"
    rep = dict(agreed=0, adjudicated=0, unresolved=0, skipped=0)
    for it in items:
        for q in it["questions"]:
            k = (it["scenario_id"], q["qid"])
            if k not in a or k not in b or not a[k]["label"] or not b[k]["label"]:
                rep["skipped"] += 1; continue
            q["labels"] = {ida: a[k]["label"], idb: b[k]["label"]}
            if a[k]["label"] == b[k]["label"]:
                q["impact_label"], q["label_source"] = a[k]["label"], "human_adjudicated"; rep["agreed"] += 1
            elif k in adj and adj[k]["label"]:
                q["labels"][adj[k]["annotator"] or "adjudicator"] = adj[k]["label"]
                q["impact_label"], q["label_source"] = adj[k]["label"], "human_adjudicated"; rep["adjudicated"] += 1
            else:
                q["impact_label"], q["label_source"] = None, "unlabelled"; rep["unresolved"] += 1
        labelled = [q for q in it["questions"] if q["label_source"] == "human_adjudicated"]
        it["provenance"]["annotators"] = sorted({x for q in labelled for x in q["labels"]}) or it["provenance"]["annotators"]
        it["provenance"]["adjudicated"] = bool(labelled) and len(labelled) == len(it["questions"])
    return items, rep
