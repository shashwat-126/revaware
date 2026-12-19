"""Phase 4.5: re-implementations (from the published/packaged descriptions) of four related invalidation strategies, run through the
SAME Context, data, retriever and cost meter as every other method. They are *style* baselines: they model the invalidation CONTRACT of
each system, not its full engineering (no GPU serving, no LLM-driven KB edits).

  FinCacheStyle       Zeng & Jin, arXiv:2607.26076 (FinCacheServe): reuse an answer only while the document VERSIONS and evidence
                      fingerprints it was generated from are unchanged. Modelled at DOCUMENT granularity: any change inside a cited
                      document invalidates; no derivation reasoning; an answer with no cited evidence is never invalidated.
  YOROStyle           yoro-cache (PyPI, software, no paper found): an entry serves only while its dependency fingerprints match. Modelled at
                      CHUNK granularity over the cited chunks plus the chunks that supply every fact in the entry's OLD dependency closure.
  ERASEStyle          Li et al., Findings of NAACL 2025 (2025.findings-naacl.168): edit the knowledge base when documents arrive; re-answer
                      what the edited KB entry directly affects. Modelled symbolically: an answer is refreshed iff its own (entity, relation)
                      fact was rewritten/deleted/inserted; NO propagation through derived keys (the paper reports weak multi-hop editing).
  SemanticCache       reuse on a query hit, no freshness check (identical to NoUpdate here because stored queries are re-asked verbatim);
  VersionedSemantic   reuse iff the query's top-k retrieved evidence is unchanged (same ids, none modified/deleted) - the 'versioned semantic'
                      baseline family in FinCacheServe's evaluation.
"""
from __future__ import annotations
from ..schemas import Decision
from .baselines import Method


def _doc(cid: str) -> str:
    return cid.split("#")[0]


def _changed_ids(ctx):
    return ctx.diff.modified_old_ids | ctx.diff.deleted_ids


def _split(ctx, answers, invalid, reason_hit, reason_ok):
    out, dec = {}, {}
    for q, a in answers.items():
        if invalid(a):
            out[q] = ctx.recompute(a); dec[q] = Decision(q, "affected", "recompute", [reason_hit], outcome="recomputed")
        else:
            out[q] = ctx.retain(a); dec[q] = Decision(q, "unaffected", "retain", [reason_ok], outcome="retained")
    return out, dec


class FinCacheStyle(Method):
    name = "FinCacheStyle"
    def update(self, ctx, answers):
        docs = {_doc(i) for i in _changed_ids(ctx)} | {_doc(i) for i in ctx.diff.added}
        return _split(ctx, answers, lambda a: any(_doc(c.chunk_id) in docs for c in a.citations), "cited_document_version_changed", "document_versions_match")


class YOROStyle(Method):
    name = "YOROStyle"
    def update(self, ctx, answers):
        supply = {}
        for f in ctx.old_ext.facts: supply.setdefault(f.key, set()).add(f.chunk_id)
        for r in ctx.old_ext.rules: supply.setdefault(r.key, set()).add(r.chunk_id) if hasattr(r, "key") else None
        changed = _changed_ids(ctx)
        def fp(a):
            deps = {c.chunk_id for c in a.citations}
            for k in {a.key} | ctx.old_graph.ancestors(a.key): deps |= supply.get(k, set())
            return deps
        return _split(ctx, answers, lambda a: bool(fp(a) & changed), "dependency_fingerprint_changed", "dependency_fingerprints_match")


class ERASEStyle(Method):
    name = "ERASEStyle"
    def update(self, ctx, answers):
        direct = set(ctx.gdiff.changed_keys) & (ctx.old_fact_keys | ctx.new_fact_keys)
        # only facts stated in text count; derived keys (graph descendants) are NOT edited
        base = {k for k in direct if k in ctx.old_fact_keys or k in ctx.new_fact_keys}
        deleted = ctx.diff.deleted_ids
        return _split(ctx, answers, lambda a: a.key in base or bool({c.chunk_id for c in a.citations} & deleted),
                      "own_fact_edited_in_kb", "no_direct_kb_edit")


class SemanticCache(Method):
    name = "SemanticCache"
    def update(self, ctx, answers):
        return _split(ctx, answers, lambda a: False, "n/a", "semantic_hit_no_freshness_check")


class VersionedSemanticCache(Method):
    name = "VersionedSemantic"
    def __init__(self, k: int = 5): self.k = k
    def update(self, ctx, answers):
        changed = _changed_ids(ctx)
        def invalid(a):
            old = [c for c, _ in ctx.ret_old.search(a.query, self.k)]
            new = [c for c, _ in ctx.ret_new.search(a.query, self.k)]
            return {ctx.diff.id_map.get(c, c) for c in old} != set(new) or bool(set(old) & changed)
        return _split(ctx, answers, invalid, "retrieved_evidence_changed", "retrieved_evidence_identical")


def related_methods() -> list:
    return [FinCacheStyle(), YOROStyle(), ERASEStyle(), SemanticCache(), VersionedSemanticCache()]
