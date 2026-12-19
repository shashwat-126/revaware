"""Model-assisted structured extraction with strict validation.

The model proposes facts/rules as JSON; nothing is accepted unless it passes schema checks AND is grounded:
  * relation is in the lexicon, unit matches the relation's unit, value is numeric
  * evidence_span occurs verbatim in the text that was sent
  * the entity (and every rule operand) occurs in the chunk
  * rule op in {sum, min}, >= 2 distinct operands
Phase 2.1 hardening ("LLM proposes, code verifies"): the span must also be ONE sentence, contain the entity, contain the value
(digits, thousands separators, "$", or a number word), carry a cue for the relation, and any scope must occur in the text;
`supersedes` is kept only if the span carries a replacement cue. Unverifiable facts are dropped and counted by reason
(never accepted on the model's say-so). Rejections are counted by reason (``stats``), never silently dropped. The model's
self-reported confidence is ignored.
"""
from __future__ import annotations
import json
import re
from collections import Counter
from typing import List, Tuple

from ..generation.structured_output import parse_json_block
from ..schemas import Chunk, Fact, Rule
from .lexicon import RELATIONS

SYSTEM = ("You extract structured facts from documentation. Output ONLY a JSON object. Never invent values: "
          "every item must quote the exact supporting sentence in evidence_span.")


def build_prompt(text: str) -> str:
    rels = "\n".join(f'- "{r}" (unit: {s["unit"]})' for r, s in RELATIONS.items())
    return (f"Allowed relations:\n{rels}\n\nExtract (a) numeric facts and (b) derivation rules from the text.\n"
            'JSON schema: {"facts":[{"entity":str,"relation":str,"value":number,"unit":str,"scope":str|null,'
            '"supersedes":bool,"evidence_span":str}],"rules":[{"target":str,"relation":str,"op":"sum"|"min",'
            '"operands":[str,...],"evidence_span":str}]}\n'
            "scope = a restriction such as 'members who joined after January', else null. supersedes = true only if the "
            "text says it replaces an earlier figure. A rule says the target's value is the sum/min of its operands' values.\n\n"
            f"TEXT:\n{text}")


_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
          "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_DIGITS = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_WORDS = re.compile(r"\b(?:(?:%s)(?:[- ](?:%s))?|(?:%s))(?:\s+hundred)?(?:\s+thousand)?\b" % ("|".join(_TENS), "|".join(k for k, v in _UNITS.items() if 0 < v < 10),
                    "|".join(_UNITS)), re.I)
_CUES = {"cost": r"\$|dollar|usd|cost|price|fee|bill|charg|pay|rate|subscription",
         "memory": r"memory|ram|\bmb\b|megabyte|\bgb\b|gigabyte",
         "capacity": r"requests?|req/s|per second|capacity|throughput|handle|support|sustain",
         "timeout": r"second|timeout|time out|times out|expire|abort|time-out",
         "waiting period": r"day|wait|period|before|after|eligible",
         "claim limit": r"claim|cover|limit|up to|maximum|reimburs|\$|dollar",
         "deductible": r"deduct|excess|out-of-pocket|co-?pay|\$|dollar"}
_SUPERSEDE_CUE = re.compile(r"replac|supersed|instead of|no longer|previous|formerly|now |updated|effective|changed", re.I)


_UNIT_VARIANTS = {"dollars per month": {"usd per month", "dollar per month", "dollars/month", "usd/month", "dollars a month", "$ per month", "dollars monthly"},
                  "megabytes": {"mb", "megabyte", "mbs"}, "requests per second": {"req/s", "requests/second", "request per second", "rps", "requests/sec"},
                  "seconds": {"s", "sec", "secs", "second"}, "days": {"day"}, "dollars": {"usd", "dollar", "$"}}


def canonical_unit(relation: str, unit) -> str:
    """Trivial spelling variants of the relation's unit map to it (case, plural, abbreviation). Anything else is returned unchanged and later rejected."""
    canon = RELATIONS[relation]["unit"]; u = str(unit or "").strip().lower()
    return canon if u == canon or u in _UNIT_VARIANTS.get(canon, ()) else unit


def snap_span(span: str, text: str):
    """If `span` is not verbatim in text but matches it up to case, whitespace and surrounding punctuation, return the EXACT slice of text; else None.
    Only a unique match is accepted. The returned span is always real text, so the verification guarantee is unchanged."""
    toks = span.strip().strip("\"'`").rstrip(".").split()
    if not toks: return None
    ms = list(re.finditer(r"\s+".join(re.escape(t) for t in toks), text, re.I))
    return ms[0].group(0) if len(ms) == 1 else None


def numbers_with_pos(span: str) -> list:
    """(value, start, end) for every number a human would read in the span (digits with separators, spelled-out numbers up to the thousands)."""
    out = [(float(m.group(0).replace(",", "")), m.start(), m.end()) for m in _DIGITS.finditer(span)]
    for m in _WORDS.finditer(span):
        t = re.split(r"[-\s]+", m.group(0).lower()); v = 0
        for w in t:
            if w in _UNITS: v += _UNITS[w]
            elif w in _TENS: v += _TENS[w]
            elif w == "hundred": v = (v or 1) * 100
            elif w == "thousand": v = (v or 1) * 1000
        out.append((float(v), m.start(), m.end()))
    return out


def numbers_in(span: str) -> set:
    return {v for v, _, _ in numbers_with_pos(span)}


# the number must be ATTACHED to its relation's unit (a year, a count or a version number in the same sentence is not the value)
_AFTER = {"cost": r"^\s*(?:dollars?|usd|a month|per month|each month|every month|monthly|/month)", "memory": r"^\s*-?\s*(?:mb|megabytes?)\b",
          "capacity": r"^\s*(?:requests?|reqs?|req/s)", "timeout": r"^\s*-?\s*(?:seconds?|secs?)\b", "waiting period": r"^\s*-?\s*days?\b",
          "claim limit": r"^\s*(?:dollars?|usd)", "deductible": r"^\s*(?:dollars?|usd)"}
_DOLLAR_BEFORE = ("cost", "claim limit", "deductible")


def value_attached(span: str, value: float, relation: str) -> bool:
    for v, a, b in numbers_with_pos(span):
        if abs(v - value) > 1e-6: continue
        if relation in _DOLLAR_BEFORE and span[max(0, a - 2):a].rstrip().endswith("$"): return True
        if re.search(_AFTER.get(relation, "."), span[b:b + 30].lower()): return True
    return False


def _one_sentence(span: str) -> bool:
    return re.search(r"[.!?]\s+[A-Z]", span.strip()) is None and "\n" not in span.strip()


class LLMExtractor:
    def __init__(self, client):
        self.client, self.stats, self.calls = client, Counter(), 0

    def extract(self, text: str, chunk: Chunk) -> Tuple[List[Fact], List[Rule]]:
        self.calls += 1
        try:
            obj = parse_json_block(self.client.complete(SYSTEM, build_prompt(text), max_tokens=900).text)
        except Exception as e:                       # malformed output / API failure -> explicit, counted
            self.stats[f"call_failed:{type(e).__name__}"] += 1
            return [], []
        facts, rules = [], []
        for it in obj.get("facts", []) or []:
            why = self._check_fact(it, text)
            if not why and isinstance(it, dict):
                for n in it.get("_norm", []): self.stats[f"normalised:{n}"] += 1
            if why: self.stats[f"rejected_fact:{why}"] += 1; continue
            sup = bool(it.get("supersedes", False))
            if sup and not _SUPERSEDE_CUE.search(it["evidence_span"]):
                sup = False; self.stats["supersedes_unverified_cleared"] += 1
            facts.append(Fact(it["entity"], it["relation"], float(it["value"]), RELATIONS[it["relation"]]["unit"],
                              it.get("scope") or None, sup, chunk.chunk_id, chunk.version_id,
                              it["evidence_span"], "llm_structured"))
            self.stats["accepted_fact"] += 1
        for it in obj.get("rules", []) or []:
            why = self._check_rule(it, text)
            if why: self.stats[f"rejected_rule:{why}"] += 1; continue
            rules.append(Rule(it["target"], it["relation"], it["op"], list(dict.fromkeys(it["operands"])), "llm_structured",
                              chunk.chunk_id, chunk.version_id, it["evidence_span"]))
            self.stats["accepted_rule"] += 1
        return facts, rules

    @staticmethod
    def _check_fact(it: dict, text: str):
        if not isinstance(it, dict): return "not_object"
        if it.get("relation") not in RELATIONS: return "unknown_relation"
        cu = canonical_unit(it["relation"], it.get("unit"))
        if cu != RELATIONS[it["relation"]]["unit"]: return "unit_mismatch"
        if it.get("unit") != cu: it["unit"] = cu; it.setdefault("_norm", []).append("unit")
        try: float(it["value"])
        except (KeyError, TypeError, ValueError): return "bad_value"
        if isinstance(it.get("evidence_span"), str) and it["evidence_span"] not in text:
            sn = snap_span(it["evidence_span"], text)
            if sn: it["evidence_span"] = sn; it.setdefault("_norm", []).append("span")
        if not it.get("evidence_span") or it["evidence_span"] not in text: return "span_not_in_text"
        if not it.get("entity") or it["entity"] not in text: return "entity_not_in_text"
        span = it["evidence_span"]
        if not _one_sentence(span): return "span_not_one_sentence"
        if it["entity"] not in span:
            m = re.search(re.escape(it["entity"]), span, re.I)          # case-only difference: snap to the casing actually present in the quoted span
            if not m: return "entity_not_in_span"
            it["entity"] = m.group(0); it.setdefault("_norm", []).append("entity_case")
        if round(float(it["value"]), 6) not in {round(x, 6) for x in numbers_in(span)}: return "value_not_in_span"
        if not value_attached(span, float(it["value"]), it["relation"]): return "value_not_attached_to_unit"
        if not re.search(_CUES.get(it["relation"], "."), span, re.I): return "relation_cue_missing"
        if it.get("scope") and str(it["scope"]).lower() not in text.lower(): return "scope_not_in_text"
        return None

    @staticmethod
    def _check_rule(it: dict, text: str):
        if not isinstance(it, dict): return "not_object"
        if it.get("relation") not in RELATIONS: return "unknown_relation"
        if it.get("op") not in ("sum", "min"): return "bad_op"
        ops = it.get("operands") or []
        if len(set(ops)) < 2: return "too_few_operands"
        if not it.get("evidence_span") or it["evidence_span"] not in text: return "span_not_in_text"
        if not it.get("target") or any(x not in text for x in [it["target"], *ops]): return "entity_not_in_text"
        if not _one_sentence(it["evidence_span"]): return "span_not_one_sentence"
        if any(x not in it["evidence_span"] for x in [it["target"], *ops]): return "entity_not_in_span"
        return None
