from __future__ import annotations
from typing import Dict, List, Tuple
from ..extraction.fact_extractor import sentences
from ..extraction.lexicon import RELATIONS
from ..schemas import AnswerRecord, Decision, split_key
from .uncertainty_policy import UncertaintyConfig, classify


def changed_sentences(diff, old, new) -> List[Tuple[str, str]]:
    """(chunk_id, sentence) for every sentence added/removed/edited by the revision."""
    out = []
    norm = lambda s: " ".join(s.lower().split())
    for oid, nid in diff.modified:
        a = {norm(s): s for s in sentences(old.chunks[oid].text)}
        b = {norm(s): s for s in sentences(new.chunks[nid].text)}
        out += [(nid, b[k]) for k in b.keys() - a.keys()] + [(oid, a[k]) for k in a.keys() - b.keys()]
    for nid in diff.added: out += [(nid, s) for s in sentences(new.chunks[nid].text)]
    for oid in diff.deleted: out += [(oid, s) for s in sentences(old.chunks[oid].text)]
    return out


def is_unparsed(key: str) -> bool:
    """True when the question could not be parsed into an (entity, relation) key (answer record has an empty key)."""
    return "|" not in key


def mentions(sentence: str, key: str) -> bool:
    # An unparsed key carries no entity/relation, so lexical matching is impossible. Returning False here is NOT
    # a statement that the answer is unaffected: ImpactAnalyzer.signals() raises the separate `unparsed` signal,
    # which the policy routes to revalidation (Phase 1.2; this was a silent-retention blind spot before).
    if is_unparsed(key):
        return False
    e, r = split_key(key)
    return e in sentence and any(a.lower() in sentence.lower() for a in RELATIONS[r]["aliases"])


class ImpactAnalyzer:
    """Revision impact diagnosis: affected / uncertain / unaffected per stored answer."""
    def __init__(self, cfg: UncertaintyConfig | None = None):
        self.cfg = cfg or UncertaintyConfig()

    def signals(self, a: AnswerRecord, ctx, changes) -> dict:
        key = a.key
        og, ng, gd, diff = ctx.old_graph, ctx.new_graph, ctx.gdiff, ctx.diff
        anc = {key} | og.ancestors(key)
        if self.cfg.use_new_graph:
            anc |= ng.ancestors(key)
        cited = {c.chunk_id for c in a.citations}
        facts_known = set(ctx.old_fact_keys) | set(ctx.new_fact_keys)
        unsupported = [k for k in anc if not (og.parents.get(k) or ng.parents.get(k)) and k not in facts_known]
        unc_anc = (og.ancestors(key, True) | ng.ancestors(key, True) | {key}) - anc
        new_unc = {e for e in ng.uncertain_edge_set() - og.uncertain_edge_set() if e[1] in anc | {key}}
        return {
            "uncertain_edge": bool(unc_anc & gd.changed_keys) or bool(new_unc),
            "known_value_change": bool(anc & gd.changed_keys),
            "rule_changed": bool(anc & gd.rule_changed),
            "evidence_deleted": bool(cited & diff.deleted_ids),
            "cited_modified": bool(cited & diff.modified_old_ids),
            "unexplained": any(mentions(s, k) for _, s in changes for k in anc),
            "unparsed": is_unparsed(key) and not diff.empty,
            "gap": (not diff.empty) and bool(unsupported),
            "depth": max(og.depth(key), ng.depth(key)),
            "n_changed_chunks": len(diff.added) + len(diff.deleted) + len(diff.modified),
            "closure_size": len(anc),
        }

    def diagnose(self, answers: Dict[str, AnswerRecord], ctx) -> Dict[str, Decision]:
        changes = changed_sentences(ctx.diff, ctx.old, ctx.new)
        out = {}
        for qid, a in answers.items():
            sig = self.signals(a, ctx, changes)
            impact, action, reasons, risk = classify(sig, self.cfg)
            out[qid] = Decision(qid, impact, action, reasons, sig, risk)
        return out
