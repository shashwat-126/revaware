from __future__ import annotations
import time
from typing import Dict, List
from ..cost import CostMeter, approx_tokens
from ..extraction.pipeline import Extractor
from ..extraction.resolve import resolve
from ..queries import parse_query, normalize_query
from ..schemas import AnswerRecord, Citation, key_of
from .prompts import SYSTEM_ANSWER, answer_prompt
from .structured_output import parse_json_block, validate_answer_json


class Reader:
    """Deterministic reader standing in for an LLM.

    mode='iterative'  : one retrieval + read per dependency hop (multi-hop agent)
    mode='single_shot': one retrieval for the whole question (conventional RAG)
    mode='oracle'     : all evidence visible (isolates retrieval from reasoning)
    """
    def __init__(self, corpus, retriever, cost: CostMeter, extractor: Extractor, k: int = 5, mode: str = "iterative",
                 normalize: bool = False):
        self.corpus, self.retriever, self.cost, self.ex, self.k, self.mode = corpus, retriever, cost, extractor, k, mode
        self.normalize = normalize

    def _split(self, chunks, entity, relation):
        facts, rules = [], []
        for c in chunks:
            f, r = self.ex.chunk(c)
            facts += [x for x in f if x.entity == entity and x.relation == relation]
            rules += [x for x in r if x.target_entity == entity and x.relation == relation]
        return facts, rules

    def answer(self, qid: str, query: str) -> AnswerRecord:
        t0 = time.perf_counter()
        pq = parse_query(query) or (normalize_query(query) if self.normalize else None)
        cfg = {"mode": self.mode, "k": self.k, "retrieval": self.retriever.name if self.retriever else "all",
               "extractor": self.ex.level}
        if pq is None:
            return AnswerRecord(qid, query, "", "abstain", None, "unparsed_query", version_id=self.corpus.version_id,
                                generation_config=cfg)
        entity, relation = pq
        seen_chunks = set()

        if self.mode == "iterative":
            def provider(e, r):
                q = f"{r} {e}"
                hits = self.retriever.search(q, self.k); self.cost.retrieval_calls += 1
                chunks = [self.corpus.chunks[cid] for cid, _ in hits]
                self.cost.add_generation(sum(approx_tokens(c.text) for c in chunks) + approx_tokens(q) + 40, 40)
                seen_chunks.update(c.chunk_id for c in chunks)
                return self._split(chunks, e, r)
        else:
            if self.mode == "single_shot":
                hits = self.retriever.search(query, self.k); self.cost.retrieval_calls += 1
                chunks = [self.corpus.chunks[cid] for cid, _ in hits]
            else:
                chunks = self.corpus.chunk_list()
            self.cost.add_generation(sum(approx_tokens(c.text) for c in chunks) + approx_tokens(query) + 40, 60)
            seen_chunks.update(c.chunk_id for c in chunks)
            pool = {}
            for c in chunks:
                f, r = self.ex.chunk(c)
                for x in f: pool.setdefault(x.key, ([], []))[0].append(x)
                for x in r: pool.setdefault(x.key, ([], []))[1].append(x)
            provider = lambda e, r: pool.get(key_of(e, r), ([], []))

        res = resolve(entity, relation, provider)
        self.cost.wall_s += time.perf_counter() - t0
        claims = [f"{entity} {relation} = {res.value:g}"] if res.state == "value" else []
        return AnswerRecord(qid, query, key_of(entity, relation), res.state, res.value, res.reason, claims,
                            res.citations, sorted(set(res.trace)), self.corpus.version_id, "valid", cfg)


class LLMReader:
    """Single-shot structured-output reader backed by an LLM client (Experiment 9).
    Retrieval + one generation call per question; outputs are schema- and citation-validated."""
    def __init__(self, corpus, retriever, cost: CostMeter, client, k: int = 5):
        self.corpus, self.retriever, self.cost, self.client, self.k = corpus, retriever, cost, client, k
        self.problems: List[str] = []

    def answer(self, qid: str, query: str) -> AnswerRecord:
        pq = parse_query(query) or normalize_query(query)      # free wording still gets a dependency key (the model reads the text itself)
        key = key_of(*pq) if pq else ""
        hits = self.retriever.search(query, self.k); self.cost.retrieval_calls += 1
        chunks = [self.corpus.chunks[cid] for cid, _ in hits]
        cfg = {"mode": "llm_single_shot", "k": self.k, "model": getattr(self.client, "model", "?")}
        try:
            r = self.client.complete(SYSTEM_ANSWER, answer_prompt(query, chunks))
            self.cost.generation_calls += 1; self.cost.add_llm(r.input_tokens, r.output_tokens, getattr(r, "usage_source", "estimated"))
            obj, probs = validate_answer_json(parse_json_block(r.text), self.corpus.chunks)
            self.problems += probs
        except Exception as e:
            self.problems.append(f"generation_failed:{e!r}")
            return AnswerRecord(qid, query, key, "abstain", None, "generation_failed", version_id=self.corpus.version_id,
                                generation_config=cfg, generation_failed=True)
        cits = [Citation(c["chunk_id"], self.corpus.version_id, c["span"]) for c in obj["citations"]]
        return AnswerRecord(qid, query, key, obj["state"], obj["value"], obj["reason"], obj["claims"], cits,
                            [c.chunk_id for c in chunks], self.corpus.version_id, "valid", cfg)
