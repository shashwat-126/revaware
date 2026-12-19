from __future__ import annotations
from ..schemas import AnswerRecord, split_key


def revalidate_against_index(answer: AnswerRecord, index):
    """Re-derive the answer's key from the current evidence index. Returns (still_valid, resolution)."""
    if "|" not in answer.key:   # unparsed question: nothing to re-derive -> cannot be validated (forces recompute)
        return False, None
    e, r = split_key(answer.key)
    res = index.evaluate(e, r)
    return res.signature() == answer.signature(), res
