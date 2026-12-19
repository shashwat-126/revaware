"""Produce submissions: from this project's methods (scenario-format only) or text-natively with a model (any bench item)."""
from __future__ import annotations
import difflib
import json
from collections import Counter
from typing import List

from ..experiments.context import Context, RunConfig
from ..generation.headroom import complete_with_headroom
from ..generation.structured_output import parse_json_block
from ..experiments.llm_baselines import SYSTEM_JUDGE


def changed_lines(item: dict, cap: int = 15) -> List[str]:
    out = []
    for name in sorted(set(item["documents"]["v1"]) | set(item["documents"]["v2"])):
        a = item["documents"]["v1"].get(name, "").splitlines(); b = item["documents"]["v2"].get(name, "").splitlines()
        for ln in difflib.unified_diff(a, b, lineterm="", n=0):
            if ln[:1] in "+-" and ln[:3] not in ("+++", "---") and ln[1:].strip():
                out.append(f"{'ADDED' if ln[0] == '+' else 'REMOVED'}: {ln[1:].strip()}")
    return out[:cap] + ([f"(... {len(out) - cap} more changed lines)"] if len(out) > cap else [])


def submission_from_method(method, scenarios, cfg: RunConfig, system: str | None = None) -> dict:
    """Run a Method (NoUpdate, FullRefresh, ProvenanceOnly, UncertaintyAware, ...) on Scenario objects."""
    decisions, tokens = [], 0
    for sc in scenarios:
        ctx = Context(sc, cfg)
        ctx.reset_cost()
        _, dec = method.update(ctx, ctx.initial_answers())
        tokens += ctx.cost.total_tokens
        for qid, d in dec.items():
            decisions.append(dict(scenario_id=sc.scenario_id, qid=qid, action=d.action, **({"risk": d.risk} if d.risk is not None else {})))
    return dict(system=system or method.name, decisions=decisions, cost=dict(tokens=tokens))


def submission_from_llm_text_judge(client, items: List[dict], system: str = "LLMTextJudge", cap: int = 15) -> dict:
    """Text-native baseline: ask a model whether the changed lines affect each stored answer.  Failure -> recompute."""
    decisions, tokens, stats = [], 0, Counter()
    for it in items:
        changes = "\n".join(f"- {c}" for c in changed_lines(it, cap)) or "(no changed lines)"
        for q in it["questions"]:
            sa = q["stored_answer_v1"]
            stored = sa.get("text") or (f"abstained" if sa.get("state") == "abstain" else str(sa.get("value")))
            prompt = f"Question: {q['text']}\nStored answer: {stored}\n\nChanged sentences in the revision:\n{changes}"
            action = "recompute"
            try:
                r = complete_with_headroom(client, SYSTEM_JUDGE, prompt, (160, 1024))
                tokens += r.input_tokens + r.output_tokens
                v = parse_json_block(r.text)["affected"]
                if not isinstance(v, bool): raise ValueError("non-boolean")
                action = "recompute" if v else "retain"
            except Exception as e:
                stats[type(e).__name__] += 1
            decisions.append(dict(scenario_id=it["scenario_id"], qid=q["qid"], action=action))
    return dict(system=system, decisions=decisions, cost=dict(tokens=tokens), failures=dict(stats))
