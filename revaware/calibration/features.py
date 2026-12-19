"""Cheap, generic risk features computed from the revision itself (no gold, no model call)."""
from __future__ import annotations
import re
from typing import List, Sequence, Tuple

from ..impact.uncertainty_policy import RISK_FEATURES
from ..schemas import split_key

STOP = set("what is the of a an to in for how much many does do are my our i you it and or with on at by be can should".split())
FEATURES_V2 = RISK_FEATURES + ["topic_overlap", "entity_in_change", "value_in_change", "n_changed_sentences"]


def _tok(s: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOP}


def extra_features(a, changes: Sequence[Tuple[str, str]]) -> dict:
    """topic_overlap: best share of the question's content words found in one changed sentence.
    entity_in_change: a changed sentence names the answer's entity.  value_in_change: a changed sentence contains
    the stored value.  n_changed_sentences: how much text moved (capped)."""
    q = _tok(a.query)
    best, ent_hit, val_hit = 0.0, False, False
    ent = split_key(a.key)[0].lower() if "|" in (a.key or "") else ""
    val = None
    if a.value is not None:
        v = float(a.value)
        val = str(int(v)) if v == int(v) else str(v)
    for _, s in changes:
        low = s.lower()
        if q:
            best = max(best, len(q & _tok(s)) / len(q))
        if ent and ent in low:
            ent_hit = True
        if val and re.search(rf"(?<![0-9.]){re.escape(val)}(?![0-9])", s):
            val_hit = True
    return dict(topic_overlap=best, entity_in_change=float(ent_hit), value_in_change=float(val_hit),
                n_changed_sentences=min(len(changes), 10) / 10.0)


def vector_v2(sig: dict, extra: dict) -> List[float]:
    return [float(sig["unexplained"]), float(sig["gap"]), float(sig["cited_modified"]), float(sig["depth"]) / 3.0,
            min(float(sig["n_changed_chunks"]), 10.0) / 10.0, extra["topic_overlap"], extra["entity_in_change"],
            extra["value_in_change"], extra["n_changed_sentences"]]
