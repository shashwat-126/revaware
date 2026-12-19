"""Structure-based extraction for free-form prose (level 'robust').

Instead of matching whole-sentence templates it finds (a) entity mentions, (b) number+unit quantities and (c) lists of
entities joined by 'and/or', then decides relation from unit/cue words and the subject from proximity or the chunk heading.
Known limits (documented, measured): entities need >= 2 capitalised tokens; only relations in the lexicon; only
sum/min aggregations; no cross-sentence coreference beyond the chunk heading / previous sentence.
"""
from __future__ import annotations
import re
from typing import List, Optional, Tuple

from ..schemas import Chunk, Fact, Rule
from .lexicon import ENT, RELATIONS, SCOPE_RX, SUPERSEDE_RX

_ENT = re.compile(ENT)
_DET = {"The", "A", "An", "Its", "Their", "This", "These", "That", "Our", "Each"}
_NUM = r"(?P<v>\d+(?:,\d{3})*(?:\.\d+)?)"
_UNITS: List[Tuple[str, re.Pattern]] = [
    ("capacity", re.compile(_NUM + r"\s*(?:requests?\s+per\s+second|req/s|rps)\b", re.I)),
    ("cost", re.compile(_NUM + r"[\s-]*(?:dollars?\s+(?:per|a|each)\s+month|dollars?\s+monthly)\b", re.I)),
    ("memory", re.compile(_NUM + r"\s*(?:megabytes?|MB)\b", re.I)),
    ("timeout", re.compile(_NUM + r"[\s-]*seconds?\b", re.I)),
    ("waiting period", re.compile(_NUM + r"[\s-]*days?\b", re.I)),
    ("$", re.compile(_NUM + r"[\s-]*dollars?\b", re.I)),            # resolved by cue words below
]
_MONEY_CUES = [("deductible", re.compile(r"deductible|excess", re.I)),
               ("claim limit", re.compile(r"claim|cap(?:ped|s)?\b|ceiling|covers|paid up to|pays? up to|limit", re.I))]
_PRON = re.compile(r"^(?:Its|It|Their|This|That)\b")
_JOIN = re.compile(r"^\s*(?:,\s*and|,\s*or|,|\band\b|\bor\b|&)\s*$", re.I)
_MIN = re.compile(r"shorter|smaller|smallest|lowest|weakest|slowest|minimum|bottleneck|limited by|least|fewest", re.I)
_SUM = re.compile(r"\bsum\b|\btotal\b|combined|adding up|add up|together|altogether|aggregate", re.I)


def mentions(sentence: str) -> List[Tuple[int, int, str]]:
    """Entity mentions: >= 2 capitalised tokens after stripping a leading determiner."""
    out = []
    for m in _ENT.finditer(sentence):
        toks = m.group(0).split(" ")
        off = m.start()
        while toks and toks[0] in _DET:
            off += len(toks[0]) + 1
            toks = toks[1:]
        if len(toks) >= 2:
            out.append((off, m.end(), " ".join(toks)))
    return out


def heading_entity(chunk_text: str) -> Optional[str]:
    first = chunk_text.strip().splitlines()[0] if chunk_text.strip() else ""
    if first.startswith("#"):
        ms = mentions(first.lstrip("# ").strip())
        return ms[0][2] if ms else None
    return None


def _relation_from_cues(sentence: str) -> Optional[str]:
    best, best_len = None, 0
    low = sentence.lower()
    for rel, spec in RELATIONS.items():
        for a in spec["aliases"]:
            # Phase 2 fix: whole-word match. A plain substring test let the alias "MB" fire inside "co-mb-ined" and mislabelled
            # a cost rule as a memory rule (found on the extraction dev set, not on any held-out set).
            if len(a) > best_len and not a.startswith("-") and re.search(r"(?<![a-z0-9])" + re.escape(a.lower()) + r"(?![a-z0-9])", low):
                best, best_len = rel, len(a)
    return best


def robust_facts(sentence: str, chunk: Chunk, prev_entity: Optional[str], next_sentence: str = "") -> List[Fact]:
    ents = mentions(sentence)
    head = heading_entity(chunk.text)
    out: List[Fact] = []
    for rel, rx in _UNITS:
        for m in rx.finditer(sentence):
            r = rel
            if rel == "$":
                r = next((name for name, c in _MONEY_CUES if c.search(sentence)), None)
                if r is None:
                    continue
            before = [e for e in ents if e[1] <= m.start()]
            after = [e for e in ents if e[0] >= m.end()]
            if before and not (_PRON.match(sentence) and before[-1][0] > m.start()):
                subj = before[-1][2]
            elif _PRON.match(sentence):
                subj = head or prev_entity
            elif after:
                subj = after[0][2]
            else:
                subj = None
            if not subj:
                continue
            sm = SCOPE_RX.search(sentence, m.end())
            scope = sm.group("scope").strip() if sm else None
            sup = bool(SUPERSEDE_RX.search(sentence) or (next_sentence.startswith("This ") and SUPERSEDE_RX.search(next_sentence)))
            v = float(m.group("v").replace(",", ""))
            out.append(Fact(subj, r, v, RELATIONS[r]["unit"], scope, sup, chunk.chunk_id, chunk.version_id, sentence, "robust"))
    return out


def robust_rule(sentence: str, chunk: Chunk) -> Optional[Rule]:
    if re.search(r"\d", sentence):
        return None
    ents = mentions(sentence)
    if len(ents) < 2:
        return None
    # longest run of entities joined only by commas / and / or
    best: List[Tuple[int, int, str]] = []
    run = [ents[0]]
    for a, b in zip(ents, ents[1:]):
        if _JOIN.match(sentence[a[1]:b[0]]):
            run.append(b)
        else:
            if len(run) > len(best): best = run
            run = [b]
    if len(run) > len(best): best = run
    if len(best) < 2:
        return None
    ops = [e[2] for e in best]
    others = [e[2] for e in ents if e[2] not in ops]
    head = heading_entity(chunk.text)
    target = others[0] if others else (head if head and head not in ops else None)
    rel = _relation_from_cues(sentence)
    op = "min" if _MIN.search(sentence) else ("sum" if _SUM.search(sentence) else None)
    if not (target and rel and op):
        return None
    return Rule(target, rel, op, ops, "robust", chunk.chunk_id, chunk.version_id, sentence.rstrip("."))
