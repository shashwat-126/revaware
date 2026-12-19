"""Relation lexicon and regex pattern builders.

Levels
------
basic : regex-only extractor (the stage-1 baseline; template-bound by design)
broad : adds paraphrase forms and scope detection; stands in for a structured
        (LLM-style) extractor that is evaluated against the basic one.
"""
from __future__ import annotations
import re
from typing import Dict, List, Tuple

ENT = r"[A-Z][A-Za-z0-9]*(?: [A-Z][A-Za-z0-9]*)*"
NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"      # allows thousands separators: 1,200 -> 1200 (never 200)
PREFIX = r"^(?:Update: |Note: )?"

RELATIONS: Dict[str, dict] = {
    "capacity": dict(
        unit="requests per second", domain="tech",
        aliases=["capacity", "requests per second", "req/s"],
        basic=[r"(?P<e>{ENT}) (?:now )?(?:supports|handles) (?P<v>{NUM}) requests per second"],
        broad=[r"(?P<e>{ENT}) is rated for (?P<v>{NUM}) requests per second",
               r"(?P<e>{ENT}) can sustain (?P<v>{NUM}) requests per second"],
        render=["{E} supports {V} requests per second", "The capacity of {E} is {V} requests per second"],
        render_para=["{E} is rated for {V} requests per second", "{E} can sustain {V} requests per second"]),
    "timeout": dict(
        unit="seconds", domain="tech",
        aliases=["timeout", "time out", "times out", "-second"],
        basic=[r"(?P<e>{ENT}) times out after (?P<v>{NUM}) seconds"],
        broad=[r"(?P<e>{ENT}) is configured with a (?P<v>{NUM})-second timeout"],
        render=["{E} times out after {V} seconds", "The timeout of {E} is {V} seconds"],
        render_para=["{E} is configured with a {V}-second timeout"]),
    "memory": dict(
        unit="megabytes", domain="tech",
        aliases=["memory", "megabytes", "MB", "RAM"],
        basic=[r"(?P<e>{ENT}) requires (?P<v>{NUM}) megabytes of memory"],
        broad=[r"(?P<e>{ENT}) is allocated (?P<v>{NUM}) MB of RAM"],
        render=["{E} requires {V} megabytes of memory", "The memory of {E} is {V} megabytes"],
        render_para=["{E} is allocated {V} MB of RAM"]),
    "cost": dict(
        unit="dollars per month", domain="tech",
        aliases=["cost", "dollars", "billed"],
        basic=[r"(?P<e>{ENT}) costs (?P<v>{NUM}) dollars per month"],
        broad=[r"(?P<e>{ENT}) is billed at (?P<v>{NUM}) dollars monthly"],
        render=["{E} costs {V} dollars per month", "The cost of {E} is {V} dollars per month"],
        render_para=["{E} is billed at {V} dollars monthly"]),
    "waiting period": dict(
        unit="days", domain="policy",
        aliases=["waiting period", "-day"],
        basic=[r"(?P<e>{ENT}) has a waiting period of (?P<v>{NUM}) days"],
        broad=[r"(?P<e>{ENT}) imposes a (?P<v>{NUM})-day waiting period"],
        render=["{E} has a waiting period of {V} days", "The waiting period of {E} is {V} days"],
        render_para=["{E} imposes a {V}-day waiting period"]),
    "claim limit": dict(
        unit="dollars", domain="policy",
        aliases=["claim limit", "claim"],
        basic=[r"(?P<e>{ENT}) covers claims up to (?P<v>{NUM}) dollars"],
        broad=[r"(?P<e>{ENT}) caps each claim at (?P<v>{NUM}) dollars"],
        render=["{E} covers claims up to {V} dollars", "The claim limit of {E} is {V} dollars"],
        render_para=["{E} caps each claim at {V} dollars"]),
    "deductible": dict(
        unit="dollars", domain="policy",
        aliases=["deductible"],
        basic=[r"(?P<e>{ENT}) carries a deductible of (?P<v>{NUM}) dollars"],
        broad=[r"(?P<e>{ENT}) applies a (?P<v>{NUM})-dollar deductible"],
        render=["{E} carries a deductible of {V} dollars", "The deductible of {E} is {V} dollars"],
        render_para=["{E} applies a {V}-dollar deductible"]),
}
RELATION_NAMES: List[str] = list(RELATIONS)
REL_ALT = "|".join(re.escape(r) for r in sorted(RELATION_NAMES, key=len, reverse=True))
LIST = rf"{ENT}(?:, {ENT})*(?: and {ENT})?"

SCOPE_RX = re.compile(r",? (?:but )?only (?:in|for|during|on|within) (?P<scope>[^.]+)")
SUPERSEDE_RX = re.compile(r"supersede|replaces the earlier|no longer applies", re.I)

_cache: Dict[str, list] = {}


def _fill(p: str) -> str:
    return p.replace("{ENT}", ENT).replace("{NUM}", NUM)


def fact_patterns(level: str) -> List[Tuple[str, "re.Pattern"]]:
    key = "f:" + level
    if key in _cache:
        return _cache[key]
    pats = []
    for rel, spec in RELATIONS.items():
        unit = re.escape(spec["unit"])
        universal = "The " + re.escape(rel) + " (?:of|for) (?P<e>{ENT}) is (?:now )?(?P<v>{NUM}) " + unit
        forms = list(spec["basic"]) + [universal]
        if level == "broad":
            forms += spec["broad"]
        for f in forms:
            pats.append((rel, re.compile(PREFIX + _fill(f))))
    _cache[key] = pats
    return pats


def rule_patterns(level: str) -> List[Tuple[str, str, "re.Pattern"]]:
    """(op, form, regex)"""
    key = "r:" + level
    if key in _cache:
        return _cache[key]
    pats = [
        ("sum", "basic", re.compile(rf"^The total (?P<r>{REL_ALT}) of (?P<t>{ENT}) is the sum of the (?P=r) of (?P<ops>{LIST})")),
        ("min", "basic", re.compile(rf"^The effective (?P<r>{REL_ALT}) of (?P<t>{ENT}) is the minimum of the (?P=r) of (?P<ops>{LIST})")),
    ]
    if level == "broad":
        pats += [
            ("sum", "broad", re.compile(rf"^(?P<ops>{LIST}) together provide the combined (?P<r>{REL_ALT}) of (?P<t>{ENT})")),
            ("min", "broad", re.compile(rf"^(?P<t>{ENT}) is limited by the lowest (?P<r>{REL_ALT}) among (?P<ops>{LIST})")),
        ]
    _cache[key] = pats
    return pats


def split_list(s: str) -> List[str]:
    return [x.strip() for x in re.split(r", | and ", s) if x.strip()]
