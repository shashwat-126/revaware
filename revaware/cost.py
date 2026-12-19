"""Cost accounting (counts, tokens, modeled and wall-clock latency)."""
from __future__ import annotations
from dataclasses import dataclass, asdict


# The ONE documented estimator used wherever no provider usage is available (offline/simulated model calls).
# It is a word-count heuristic, not tokenizer output or billing; its id is written next to every cost output.
ESTIMATOR_ID = "words*1.3+1 (revaware.cost.approx_tokens v1)"
MEASURED, ESTIMATED = "measured", "estimated"


def approx_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3) + 1


@dataclass
class CostMeter:
    retrieval_calls: int = 0
    generation_calls: int = 0
    extraction_calls: int = 0
    validation_calls: int = 0
    validation_checks: int = 0  # cheap local deterministic checks (no LLM)
    input_tokens: int = 0          # total = measured + estimated (kept for backward compatibility)
    output_tokens: int = 0
    measured_input_tokens: int = 0   # provider-reported usage (live model calls only)
    measured_output_tokens: int = 0
    estimated_input_tokens: int = 0  # ESTIMATOR_ID applied to text (offline / simulated calls)
    estimated_output_tokens: int = 0
    wall_s: float = 0.0
    answers_recomputed: int = 0
    answers_revalidated: int = 0
    answers_retained: int = 0

    def add_llm(self, in_tok: int, out_tok: int, source: str = ESTIMATED) -> None:
        if source not in (MEASURED, ESTIMATED):
            raise ValueError(f"token source must be {MEASURED!r} or {ESTIMATED!r}, got {source!r}")
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        if source == MEASURED:
            self.measured_input_tokens += in_tok; self.measured_output_tokens += out_tok
        else:
            self.estimated_input_tokens += in_tok; self.estimated_output_tokens += out_tok

    def add_generation(self, in_tok: int, out_tok: int = 40, source: str = ESTIMATED) -> None:
        self.generation_calls += 1
        self.add_llm(in_tok, out_tok, source)

    def add_validation(self, in_tok: int, out_tok: int = 20, source: str = ESTIMATED) -> None:
        self.validation_calls += 1
        self.add_llm(in_tok, out_tok, source)

    def add_extraction(self, in_tok: int, out_tok: int = 60, source: str = ESTIMATED) -> None:
        self.extraction_calls += 1
        self.add_llm(in_tok, out_tok, source)

    @property
    def token_source(self) -> str:
        m = self.measured_input_tokens + self.measured_output_tokens
        e = self.estimated_input_tokens + self.estimated_output_tokens
        return "none" if not (m or e) else MEASURED if not e else ESTIMATED if not m else "mixed"

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def estimated_cost_usd(self, price_in: float = 3.0, price_out: float = 15.0) -> float:
        return self.input_tokens / 1e6 * price_in + self.output_tokens / 1e6 * price_out

    def modeled_latency_s(self, gen=1.5, ret=0.05, ext=1.5, val=0.8) -> float:
        """Latency model for an API-backed system (offline runs have ~0 wall time)."""
        return (self.generation_calls * gen + self.retrieval_calls * ret
                + self.extraction_calls * ext + self.validation_calls * val)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(total_tokens=self.total_tokens, est_cost_usd=self.estimated_cost_usd(),
                 modeled_latency_s=self.modeled_latency_s(), token_source=self.token_source,
                 estimator_id=ESTIMATOR_ID)
        return d
