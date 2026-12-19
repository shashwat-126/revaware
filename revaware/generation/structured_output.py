from __future__ import annotations
import json, re
from typing import Any, Dict, List, Tuple


def parse_json_block(text: str) -> Dict[str, Any]:
    """Strict JSON first; then conservative repairs for the slips models make (missing comma at a line break, trailing comma);
    last resort: scalar "key": value pairs. Truncated strings and text without any key still raise, and callers treat a missing
    required key as a failure."""
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        raise ValueError("no JSON object")
    raw = m.group(0)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as first:
        fixed = re.sub(r",\s*([}\]])", r"\1", raw)
        fixed = re.sub(r'("|\d|true|false|null|\]|\})([ \t]*\n[ \t]*)"', r'\1,\2"', fixed)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            pass
        kv = re.findall(r'"([A-Za-z_]\w*)"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?|true|false|null)', raw)
        if kv:
            return {k: json.loads(v) for k, v in kv}
        raise first


def validate_answer_json(obj: Dict[str, Any], chunks: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Schema + citation-span validation. Returns (clean_obj, problems)."""
    problems = []
    state = obj.get("state")
    if state not in ("value", "abstain"):
        problems.append("bad_state"); state = "abstain"
    val = obj.get("value")
    if state == "value":
        try: val = float(val)
        except (TypeError, ValueError): problems.append("bad_value"); state, val = "abstain", None
    else:
        val = None
    cits = []
    for c in obj.get("citations", []) or []:
        ch = chunks.get(c.get("chunk_id"))
        if ch is None or c.get("span", "") not in ch.text:
            problems.append(f"invalid_citation:{c.get('chunk_id')}")
        else:
            cits.append(c)
    return {"state": state, "value": val, "reason": str(obj.get("reason", "")),
            "claims": list(obj.get("claims", []) or []), "citations": cits}, problems
