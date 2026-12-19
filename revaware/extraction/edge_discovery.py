"""Phase 4.3 / H3: LLM-proposed derivation edges with CODE verification (not run live without an API key).

The model sees the document text plus the already-extracted facts and proposes rules {target, relation, op, operands, evidence_span}.
A proposed edge is accepted only if: (1) it passes the span checks of LLMExtractor._check_rule (single sentence, all entities in the span);
(2) every operand and the target have extracted fact values OR the target has none (unknown, so unverifiable by arithmetic -> kept as `uncertain`);
(3) when the target AND all operands have values, target == sum/min(operands) within 1e-6 (the arithmetic check rejects hallucinated structure).
Returns (confirmed, uncertain, rejected-by-reason).
"""
from __future__ import annotations
from collections import Counter
from typing import Dict, List, Tuple
from ..generation.structured_output import parse_json_block
from .llm_extractor import LLMExtractor
from .lexicon import RELATIONS

SYSTEM = "You find derivation rules in documentation. Output ONLY JSON. Every rule must quote the exact single sentence that states it."


def prompt(text: str, facts: Dict[str, float]) -> str:
    kv = "\n".join(f"- {k} = {v:g}" for k, v in sorted(facts.items()))
    return (f"Known values (entity|relation = value):\n{kv}\n\nFind rules where one entity's value is the sum or the min of other entities' values.\n"
            'JSON: {"rules":[{"target":str,"relation":str,"op":"sum"|"min","operands":[str,...],"evidence_span":str}]}\n\nTEXT:\n' + text)


def discover_edges(client, text: str, fact_values: Dict[str, float]):
    stats, confirmed, uncertain = Counter(), [], []
    try: obj = parse_json_block(client.complete(SYSTEM, prompt(text, fact_values), max_tokens=900).text)
    except Exception as e: stats[f"call_failed:{type(e).__name__}"] += 1; return confirmed, uncertain, stats
    for it in obj.get("rules", []) or []:
        why = LLMExtractor._check_rule(it, text)
        if why: stats[f"rejected:{why}"] += 1; continue
        rel = it["relation"]; tv = fact_values.get(f"{it['target']}|{rel}"); ov = [fact_values.get(f"{o}|{rel}") for o in it["operands"]]
        if tv is not None and all(v is not None for v in ov):
            exp = float(sum(ov)) if it["op"] == "sum" else float(min(ov))
            if abs(exp - tv) > 1e-6: stats["rejected:arithmetic_mismatch"] += 1; continue
            confirmed.append(it); stats["confirmed"] += 1
        else:
            uncertain.append(it); stats["uncertain_unverifiable_arithmetic"] += 1
    return confirmed, uncertain, stats


def edges_of(rules) -> set:
    return {(f"{o}|{r['relation']}", f"{r['target']}|{r['relation']}") for r in rules for o in r["operands"]}
