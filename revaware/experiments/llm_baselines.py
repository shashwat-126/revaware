"""Model-based maintenance methods (need an LLM client; every failure is counted and handled fail-safe).

LLMImpactJudge        the obvious alternative to a dependency graph: show a model the revision's changed sentences and a
                      stored answer, ask 'is this answer affected?'.  affected -> recompute, else retain.  Parse/API
                      failure -> recompute (never a silent retain).
UncertaintyAwareLLMVerify
                      the graph-based impact analysis as usual, but the 'revalidate' step is decided by a model reading
                      the cited evidence + the changes (instead of the idealised fact-index judge).
"""
from __future__ import annotations
from collections import Counter
from typing import Dict

from ..generation.headroom import complete_with_headroom
from ..generation.structured_output import parse_json_block
from ..impact.impact_analysis import changed_sentences
from ..schemas import Decision
from .baselines import Method, UncertaintyAware

SYSTEM_JUDGE = ("You decide whether a document revision invalidates a previously given answer. Output ONLY JSON: "
                '{"affected": true|false, "reason": "<short>"}. Say affected=true if the changed sentences could change the '
                "answer's value, its evidence, or any quantity it is derived from; false only if they are clearly unrelated.")
SYSTEM_VERIFY = ("You check whether a stored answer is still supported after a document revision. Output ONLY JSON: "
                 '{"still_valid": true|false, "reason": "<short>"}. still_valid=true only if the evidence below (current version) '
                 "still supports exactly the stored value, and no changed sentence conflicts with it or supersedes it.")


def _changes_text(ctx, cap: int) -> str:
    ch = changed_sentences(ctx.diff, ctx.old, ctx.new)
    return "\n".join(f"- {s}" for _, s in ch[:cap]) + (f"\n- (... {len(ch) - cap} more)" if len(ch) > cap else "") if ch else "(no sentence-level change)"


def _stored(a) -> str:
    return f"abstained ({a.reason})" if a.state == "abstain" else f"{a.value}"


class _LLMBase:
    def _ask(self, ctx, system: str, prompt: str, key: str):
        """-> (bool|None, ok). Charges the real token counts the client reports."""
        try:
            r = complete_with_headroom(self.client, system, prompt, (160, 1024))
            ctx.cost.add_validation(r.input_tokens, r.output_tokens, getattr(r, "usage_source", "estimated"))
            val = parse_json_block(r.text)[key]
            if not isinstance(val, bool):
                raise ValueError("non-boolean verdict")
            return val, True
        except Exception as e:
            self.stats[f"failed:{type(e).__name__}"] += 1
            return None, False


class LLMImpactJudge(_LLMBase, Method):
    name = "LLMImpactJudge"

    def __init__(self, client, max_changes: int = 15, name: str | None = None):
        self.client, self.max_changes, self.stats = client, max_changes, Counter()
        if name: self.name = name

    def update(self, ctx, answers):
        changes = _changes_text(ctx, self.max_changes)
        out, dec = {}, {}
        for q, a in answers.items():
            prompt = f"Question: {a.query}\nStored answer: {_stored(a)}\n\nChanged sentences in the revision:\n{changes}"
            affected, ok = self._ask(ctx, SYSTEM_JUDGE, prompt, "affected")
            if affected is None or affected:                       # failure or 'affected' -> recompute (fail-safe)
                out[q] = ctx.recompute(a)
                dec[q] = Decision(q, "affected", "recompute", ["llm_judge:affected" if ok else "llm_judge:failed->recompute"], outcome="recomputed")
            else:
                out[q] = ctx.retain(a)
                dec[q] = Decision(q, "unaffected", "retain", ["llm_judge:unaffected"], outcome="retained")
        return out, dec


class UncertaintyAwareLLMVerify(_LLMBase, UncertaintyAware):
    def __init__(self, client, name: str = "UncertaintyAware+LLMVerify", cfg=None, max_changes: int = 15):
        super().__init__(name, cfg)
        self.client, self.max_changes, self.stats = client, max_changes, Counter()

    def update(self, ctx, answers):
        decisions = self.analyzer.diagnose(answers, ctx)
        changes = _changes_text(ctx, self.max_changes)
        out = {}
        for q, a in answers.items():
            d = decisions[q]
            if d.action == "recompute":
                out[q] = ctx.recompute(a); d.outcome = "recomputed"
            elif d.action == "revalidate":
                ev = "\n".join(f"[{c.chunk_id}] {ctx.new.chunks[ctx.diff.id_map.get(c.chunk_id, c.chunk_id)].text}"
                               for c in a.citations if ctx.diff.id_map.get(c.chunk_id, c.chunk_id) in ctx.new.chunks) or "(no cited evidence)"
                prompt = f"Question: {a.query}\nStored answer: {_stored(a)}\n\nEvidence (current version):\n{ev}\n\nChanged sentences:\n{changes}"
                ok, _ = self._ask(ctx, SYSTEM_VERIFY, prompt, "still_valid")
                ctx.cost.answers_revalidated += 1
                if ok:
                    out[q] = ctx.retain(a); d.outcome = "revalidated_retained"
                else:                                           # invalid, or the check itself failed -> recompute
                    out[q] = ctx.recompute(a); d.outcome = "revalidated_recomputed"
            else:
                out[q] = ctx.retain(a); d.outcome = "retained"
        return out, decisions
