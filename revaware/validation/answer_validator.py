from __future__ import annotations
from typing import Optional


def answer_matches(state: str, value: Optional[float], gold: dict, tol: float = 1e-6) -> bool:
    """Exact match for values/identifiers; abstention matches abstention (reason not required)."""
    if state != gold["state"]:
        return False
    if state == "abstain":
        return True
    return gold["value"] is not None and value is not None and abs(float(value) - float(gold["value"])) <= tol
