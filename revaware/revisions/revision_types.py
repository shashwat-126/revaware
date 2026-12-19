from __future__ import annotations
from typing import Iterable, Set

VALUE_CHANGE, ADDITION, DELETION, RULE_CHANGE = "value_change", "addition", "deletion", "rule_change"
PARAPHRASE, CONFLICT, SUPERSESSION = "paraphrase", "conflict", "supersession"
SCOPE_CHANGE, UNRELATED, MULTI_HOP = "scope_change", "unrelated", "multi_hop"
ALL_TYPES = [VALUE_CHANGE, ADDITION, DELETION, RULE_CHANGE, PARAPHRASE, CONFLICT, SUPERSESSION,
             SCOPE_CHANGE, UNRELATED, MULTI_HOP]


def classify_fact_changes(old_table: dict, new_table: dict, old_rules: dict, new_rules: dict) -> Set[str]:
    """Label what the system observes from fact/rule tables (not the gold label)."""
    out: Set[str] = set()
    for k in set(old_table) | set(new_table):
        o, n = old_table.get(k, set()), new_table.get(k, set())
        if o == n:
            continue
        if not o:
            out.add(ADDITION)
        elif not n:
            out.add(DELETION)
        elif len(n) > len(o):
            out.add(CONFLICT)
        else:
            out.add(VALUE_CHANGE)
    for k in set(old_rules) | set(new_rules):
        if old_rules.get(k) != new_rules.get(k):
            out.add(RULE_CHANGE)
    return out
