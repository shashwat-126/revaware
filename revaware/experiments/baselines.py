"""Answer-maintenance methods. Each returns (final_answers, decisions)."""
from __future__ import annotations
from typing import Dict, Tuple
from ..impact.impact_analysis import ImpactAnalyzer
from ..impact.uncertainty_policy import UncertaintyConfig
from ..schemas import AnswerRecord, Decision, split_key


class Method:
    name = "base"
    def update(self, ctx, answers: Dict[str, AnswerRecord]) -> Tuple[Dict[str, AnswerRecord], Dict[str, Decision]]:
        raise NotImplementedError


class NoUpdate(Method):
    name = "NoUpdate"
    def update(self, ctx, answers):
        out, dec = {}, {}
        for q, a in answers.items():
            out[q] = ctx.retain(a); dec[q] = Decision(q, "unaffected", "retain", ["never_updates"], outcome="retained")
        return out, dec


class FullRefresh(Method):
    name = "FullRefresh"
    def update(self, ctx, answers):
        out, dec = {}, {}
        for q, a in answers.items():
            out[q] = ctx.recompute(a); dec[q] = Decision(q, "affected", "recompute", ["refresh_all"], outcome="recomputed")
        return out, dec


class ConventionalRAG(Method):
    """On-demand single-shot RAG over the revised corpus (no stored-answer maintenance, no multi-hop)."""
    name = "ConventionalRAG"
    def update(self, ctx, answers):
        out, dec = {}, {}
        for q, a in answers.items():
            out[q] = ctx.recompute(a, mode="single_shot"); dec[q] = Decision(q, "affected", "recompute", ["on_demand_rag"], outcome="recomputed")
        return out, dec


class ProvenanceOnly(Method):
    """Recompute iff a cited chunk was modified/deleted (classic provenance / cache invalidation)."""
    name = "ProvenanceOnly"
    def update(self, ctx, answers):
        out, dec = {}, {}
        changed = ctx.diff.modified_old_ids | ctx.diff.deleted_ids
        for q, a in answers.items():
            if {c.chunk_id for c in a.citations} & changed:
                out[q] = ctx.recompute(a); dec[q] = Decision(q, "affected", "recompute", ["cited_chunk_changed"], outcome="recomputed")
            else:
                out[q] = ctx.retain(a); dec[q] = Decision(q, "unaffected", "retain", ["cited_chunks_unchanged"], outcome="retained")
        return out, dec


class CurrentSelective(Method):
    """Prototype behaviour: OLD graph only, fact-value changes only, no uncertainty."""
    name = "CurrentSelective"
    def update(self, ctx, answers):
        out, dec = {}, {}
        for q, a in answers.items():
            closure = {a.key} | ctx.old_graph.ancestors(a.key)
            if closure & ctx.gdiff.changed_keys:
                out[q] = ctx.recompute(a); dec[q] = Decision(q, "affected", "recompute", ["old_graph_descendant_of_changed_fact"], outcome="recomputed")
            else:
                out[q] = ctx.retain(a); dec[q] = Decision(q, "unaffected", "retain", ["not_in_old_graph_closure"], outcome="retained")
        return out, dec


class OracleImpactSet(Method):
    """Non-deployable ceiling: recompute exactly the answers whose gold answer changed."""
    name = "OracleImpactSet"
    def update(self, ctx, answers):
        gold = {q["qid"]: q["gold_impact"] for q in ctx.sc.queries}
        out, dec = {}, {}
        for q, a in answers.items():
            if gold[q] == "affected":
                out[q] = ctx.recompute(a); dec[q] = Decision(q, "affected", "recompute", ["oracle"], outcome="recomputed")
            else:
                out[q] = ctx.retain(a); dec[q] = Decision(q, "unaffected", "retain", ["oracle"], outcome="retained")
        return out, dec


class UncertaintyAware(Method):
    """Proposed: old+new graph diff, explicit uncertain state, recompute / revalidate / retain."""
    def __init__(self, name="UncertaintyAware", cfg: UncertaintyConfig | None = None):
        self.name, self.analyzer = name, ImpactAnalyzer(cfg or UncertaintyConfig())

    def update(self, ctx, answers):
        decisions = self.analyzer.diagnose(answers, ctx)
        out = {}
        for q, a in answers.items():
            d = decisions[q]
            if d.action == "recompute":
                out[q] = ctx.recompute(a); d.outcome = "recomputed"
            elif d.action == "revalidate":
                ok, b = ctx.revalidate(a)
                if ok: out[q] = b; d.outcome = "revalidated_retained"
                else: out[q] = ctx.recompute(a); d.outcome = "revalidated_recomputed"
            else:
                out[q] = ctx.retain(a); d.outcome = "retained"
        return out, decisions


def standard_methods() -> list:
    return [NoUpdate(), FullRefresh(), ConventionalRAG(), ProvenanceOnly(), CurrentSelective(), OracleImpactSet(), UncertaintyAware()]
