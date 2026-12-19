"""Repackage this project's scenarios in the system-agnostic bench format (no new data: same text, same AI-drafted labels)."""
from __future__ import annotations
import hashlib, json, os
from typing import List

from .schema import BENCH_VERSION, save_bench


def from_scenarios(scenarios, origin_by_set: dict | None = None, set_name: str = "") -> List[dict]:
    out = []
    for sc in scenarios:
        ann = sc.annotation or {}
        annotators = list(ann.get("annotators") or [])
        qs = []
        for q in sc.queries:
            qs.append(dict(qid=q["qid"], text=q["text"], stored_answer_v1=dict(state=q["old"]["state"], value=q["old"].get("value"), text=None),
                           impact_label=q["gold_impact"], labels={a: q["gold_impact"] for a in annotators} or {"generator": q["gold_impact"]},
                           label_source="ai_drafted", new_answer=dict(state=q["new"]["state"], value=q["new"].get("value"), reason=q["new"].get("reason"))))
        out.append(dict(bench_version=BENCH_VERSION, scenario_id=sc.scenario_id, domain=sc.domain, split=sc.split,
                        revision_types=list(sc.revision_types), documents=dict(sc.documents), questions=qs,
                        provenance=dict(origin="synthetic" if set_name == "pilot" else "authored", annotators=annotators,
                                        adjudicated=bool(ann.get("adjudicated")), source=dict(project_set=set_name))))
    return out


def write_manifest(items: List[dict], path: str, note: str) -> dict:
    qs = [q for d in items for q in d["questions"]]
    h = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    man = dict(bench_version=BENCH_VERSION, n_scenarios=len(items), n_questions=len(qs),
               n_affected=sum(q["impact_label"] == "affected" for q in qs), n_unaffected=sum(q["impact_label"] == "unaffected" for q in qs),
               n_ambiguous=sum(q["impact_label"] == "ambiguous" for q in qs), n_unlabelled=sum(q["impact_label"] is None for q in qs),
               label_sources=sorted({q["label_source"] for q in qs}), origins=sorted({d["provenance"]["origin"] for d in items}),
               sha256=h, note=note)
    json.dump(man, open(os.path.join(path, "manifest.json"), "w"), indent=1)
    return man
