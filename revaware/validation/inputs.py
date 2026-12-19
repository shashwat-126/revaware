"""Input limits and sanity checks applied where untrusted scenario/corpus data enters the system."""
from __future__ import annotations
from typing import Dict, List, Optional

DEFAULT_LIMITS = dict(max_docs=500, max_doc_chars=1_000_000, max_total_chars=50_000_000, max_queries=10_000)


class InputError(ValueError):
    pass


def check_limits(d: dict, limits: Optional[Dict[str, int]] = None) -> List[str]:
    L = {**DEFAULT_LIMITS, **(limits or {})}; errs: List[str] = []
    for v, docs in d.get("documents", {}).items():
        if not isinstance(docs, dict):
            errs.append(f"documents.{v}:not_a_mapping"); continue
        if len(docs) > L["max_docs"]: errs.append(f"documents.{v}:too_many_docs({len(docs)}>{L['max_docs']})")
        total = 0
        for name, text in docs.items():
            if not isinstance(text, str): errs.append(f"documents.{v}.{name}:not_text"); continue
            if "\x00" in text: errs.append(f"documents.{v}.{name}:nul_byte")
            if len(text) > L["max_doc_chars"]: errs.append(f"documents.{v}.{name}:too_long({len(text)}>{L['max_doc_chars']})")
            total += len(text)
        if total > L["max_total_chars"]: errs.append(f"documents.{v}:total_too_long({total}>{L['max_total_chars']})")
    if len(d.get("queries", [])) > L["max_queries"]: errs.append(f"queries:too_many({len(d['queries'])}>{L['max_queries']})")
    return errs


def enforce(d: dict, limits: Optional[Dict[str, int]] = None, where: str = "") -> None:
    errs = check_limits(d, limits)
    if errs: raise InputError(f"{where}: {errs[:3]}")
