"""Possible-dependency (uncertain) edges from membership/replacement cues.

A sentence such as "Node Green joined Edge Mesh" changes what Edge Mesh depends on without being a derivation rule.
We cannot say HOW (no rule form), only that a dependency of a rule-governed target may have changed, so the edge is
created with status 'uncertain' and kind 'possible_dependency'. Impact analysis turns it into revalidation, never into
a confirmed impact."""
from __future__ import annotations
import re
from typing import Iterable, List, Set

from ..schemas import Chunk, Edge, Rule, key_of
from .fact_extractor import sentences
from .robust import mentions

CUE = re.compile(r"\b(?:has joined|have joined|joined|joins|was added to|were added to|has been added to|is now part of|are now part of|"
                 r"now belongs to|moved into|moved to|merged into|migrated to|was removed from|has been removed from|removed from|"
                 r"dropped from|left|retired from|replaces|replaced|replacing)\b", re.I)


def candidate_edges(chunks: Iterable[Chunk], rules: Iterable[Rule], version_id: str) -> List[Edge]:
    by_target = {}
    for r in rules:
        by_target.setdefault(r.target_entity, set()).add(r.relation)
    out: List[Edge] = []
    for ch in chunks:
        for s in sentences(ch.text):
            m = CUE.search(s)
            if not m:
                continue
            ents = [e[2] for e in mentions(s)]
            targets = [e for e in ents if e in by_target]
            others = [e for e in ents if e not in by_target]
            if not targets or not others:
                continue
            body = s.rstrip(".")
            for g in targets[:1]:
                for member in others:
                    for rel in by_target[g]:
                        out.append(Edge(key_of(member, rel), key_of(g, rel), "possible_dependency", body, "membership_cue",
                                        "uncertain", version_id))
    return out
