"""Reasoning models (e.g. gpt-oss) can spend the whole token budget thinking and return nothing, or return truncated JSON.
Try the original budget first (so existing cache entries stay valid), then a larger one."""
from __future__ import annotations
from typing import Sequence

from .structured_output import parse_json_block


def complete_with_headroom(client, system: str, prompt: str, budgets: Sequence[int] = (256, 1024)):
    for i, b in enumerate(budgets):
        try:
            r = client.complete(system, prompt, max_tokens=b)
            parse_json_block(r.text)                 # truncated / non-JSON text raises -> retry with more headroom
            return r
        except Exception:
            if i == len(budgets) - 1:
                raise
