"""Deterministic SIMULATED model for exercising the LLM plumbing offline. It is NOT a language model and its
results say nothing about real-model quality: it re-uses the offline robust extractor/reader and can inject
seeded failures (malformed JSON, ungrounded spans, wrong values) to test failure accounting."""
from __future__ import annotations
import hashlib
import json
import re

from ..extraction.pipeline import Extractor
from ..extraction.resolve import resolve
from ..queries import parse_query, normalize_query
from ..schemas import Chunk


def _u(seed: int, prompt: str, tag: str) -> float:
    return int(hashlib.sha256(f"{seed}|{tag}|{prompt}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


class SimulatedModel:
    def __init__(self, malformed: float = 0.0, ungrounded: float = 0.0, wrong_value: float = 0.0, seed: int = 0):
        self.p = dict(malformed=malformed, ungrounded=ungrounded, wrong_value=wrong_value)
        self.seed, self.ex = seed, Extractor("robust")

    def __call__(self, system: str, prompt: str) -> str:
        if _u(self.seed, prompt, "malformed") < self.p["malformed"]:
            return "Sure! Here is what I found: the answer depends on the document."
        return self._extract(prompt) if system.startswith("You extract") else self._answer(prompt)

    def _extract(self, prompt: str) -> str:
        text = prompt.split("TEXT:\n", 1)[1]
        ch = Chunk("sim#0", "sim", "v", text, hashlib.sha256(text.encode()).hexdigest()[:8])
        f, r = self.ex.chunk(ch)
        facts = [dict(entity=x.entity, relation=x.relation, value=x.value, unit=x.unit, scope=x.scope, supersedes=x.supersedes,
                      evidence_span=x.evidence_span) for x in f]
        rules = [dict(target=x.target_entity, relation=x.relation, op=x.op, operands=x.operands, evidence_span=x.evidence_span) for x in r]
        if facts and _u(self.seed, prompt, "ungrounded") < self.p["ungrounded"]:
            facts[0]["evidence_span"] = "this sentence does not occur in the source"
        return json.dumps({"facts": facts, "rules": rules})

    def _answer(self, prompt: str) -> str:
        ev, q = prompt.split("\n\nQuestion: ", 1)
        chunks = {}
        for block in re.split(r"\n\n(?=\[)", ev.replace("Evidence chunks:\n", "", 1)):
            m = re.match(r"\[([^\]]+)\]\n(.*)", block, re.S)
            if m: chunks[m.group(1)] = Chunk(m.group(1), m.group(1).split("#")[0], "v", m.group(2), "h")
        facts, rules = [], []
        for ch in chunks.values():
            f, r = self.ex.chunk(ch); facts += f; rules += r
        pq = parse_query(q.strip()) or normalize_query(q.strip())
        if pq is None:
            return json.dumps(dict(state="abstain", value=None, reason="unparsed_question", claims=[], citations=[]))
        prov = lambda e, rel: ([x for x in facts if x.entity == e and x.relation == rel], [x for x in rules if x.target_entity == e and x.relation == rel])
        res = resolve(pq[0], pq[1], prov)
        val = res.value
        if val is not None and _u(self.seed, prompt, "wrong") < self.p["wrong_value"]:
            val = round(val * 1.1, 6)
        return json.dumps(dict(state=res.state, value=val, reason=res.reason, claims=[],
                               citations=[dict(chunk_id=c.chunk_id, span=c.span) for c in res.citations]))
