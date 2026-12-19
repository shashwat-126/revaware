from __future__ import annotations
import re
from typing import Optional, Tuple
from .extraction.lexicon import ENT, REL_ALT

_Q = re.compile(rf"^What is the (?P<r>{REL_ALT}) of (?P<e>{ENT})\?$")


def parse_query(text: str) -> Optional[Tuple[str, str]]:
    m = _Q.match(text.strip())
    return (m.group("e"), m.group("r")) if m else None


def make_query(entity: str, relation: str) -> str:
    return f"What is the {relation} of {entity}?"


# ---------------------------------------------------------------------------------------------------------------
# Question normalisation (Phase 3): free-wording question -> (entity, relation) using relation cue words and the
# single >= 2-token capitalised entity mentioned. Returns None when the relation or entity is ambiguous, so the
# reader abstains instead of guessing. Cue lists were written from the dev scenarios; see docs/RESEARCH_STATUS.md.
import re as _re
from .extraction.robust import mentions as _mentions

_REL_CUES = {
    "capacity": r"capacity|requests per second|req/s|throughput|\bhandle\b|\bsustain\b",
    "timeout": r"time[ -]?out|timeout",
    "memory": r"memory|\bram\b|megabytes|\bmb\b",
    "cost": r"\bcosts?\b|\bprice\b|pricing|per month|monthly|each month|a month",
    "waiting period": r"\bwait|waiting period",
    "claim limit": r"claim limit|claim cap|\bcap\b|ceiling|most .{0,40}\bpay\b|maximum claim|\bpay\b.{0,20}single claim",
    "deductible": r"deductible|\bexcess\b",
}


def normalize_query(text: str) -> Optional[Tuple[str, str]]:
    ents = {e[2] for e in _mentions(text)}
    if len(ents) != 1:
        return None
    low = text.lower()
    scores = {r: len(_re.findall(c, low)) for r, c in _REL_CUES.items()}
    top = max(scores.values())
    best = [r for r, v in scores.items() if v == top]
    if top == 0 or len(best) != 1:
        return None
    return next(iter(ents)), best[0]
