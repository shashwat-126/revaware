"""Call-level instrumentation for LLM clients: latency, tokens, retries (bounded exponential backoff), cache hits,
structured-output validity and failures. Logs prompt hashes, not prompt content (private documents stay out of logs)."""
from __future__ import annotations
import hashlib, json, time
from collections import defaultdict
from typing import Callable, Dict, List, Optional

from .llm_client import LLMClient, LLMResponse
from .structured_output import parse_json_block


class InstrumentedClient(LLMClient):
    def __init__(self, inner: LLMClient, log_path: Optional[str] = None, max_retries: int = 2, backoff_s: float = 1.0,
                 sleep: Callable[[float], None] = time.sleep, log_content: bool = False):
        self.inner, self.model = inner, getattr(inner, "model", "?")
        self.log_path, self.max_retries, self.backoff_s, self.sleep, self.log_content = log_path, max_retries, backoff_s, sleep, log_content
        self.task = "unlabelled"; self.records: List[dict] = []

    def _log(self, rec: dict) -> None:
        self.records.append(rec)
        if self.log_path:
            with open(self.log_path, "a") as fh: fh.write(json.dumps(rec) + "\n")

    def complete(self, system: str, prompt: str, max_tokens: int = 800) -> LLMResponse:
        psha = hashlib.sha256((system + "\x00" + prompt).encode()).hexdigest()[:16]
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                r = self.inner.complete(system, prompt, max_tokens)
            except Exception as e:
                rec = dict(ts=time.time(), task=self.task, model=self.model, prompt_sha=psha, attempt=attempt + 1, error=type(e).__name__,
                           latency_s=round(time.perf_counter() - t0, 4), final=attempt == self.max_retries)
                self._log(rec)
                if attempt == self.max_retries: raise
                self.sleep(self.backoff_s * 2 ** attempt); continue
            try: parse_json_block(r.text); json_ok = True
            except Exception: json_ok = False
            rec = dict(ts=time.time(), task=self.task, model=self.model, prompt_sha=psha, attempt=attempt + 1, error=None, cached=bool(getattr(r, "cached", False)),
                       in_tokens=r.input_tokens, out_tokens=r.output_tokens, latency_s=round(time.perf_counter() - t0, 4), json_ok=json_ok, final=True)
            if self.log_content: rec["prompt"], rec["response"] = prompt, r.text
            self._log(rec); return r
        raise RuntimeError("unreachable")

    def summary(self) -> Dict[str, dict]:
        by = defaultdict(list)
        for r in self.records: by[r["task"]].append(r)
        out = {}
        for t, rs in by.items():
            ok = [r for r in rs if r["error"] is None]; live = [r for r in ok if not r["cached"]]
            lat = sorted(r["latency_s"] for r in live)
            out[t] = dict(attempts=len(rs), successful_calls=len(ok), failed_attempts=len(rs) - len(ok), retries=sum(1 for r in rs if r["attempt"] > 1),
                          calls_failed_after_retries=sum(1 for r in rs if r["error"] and r["final"]), cache_hits=sum(r["cached"] for r in ok),
                          input_tokens=sum(r["in_tokens"] for r in ok), output_tokens=sum(r["out_tokens"] for r in ok),
                          structured_output_valid=(sum(r["json_ok"] for r in ok) / len(ok)) if ok else float("nan"),
                          latency_s_p50=lat[len(lat) // 2] if lat else None, latency_s_p95=lat[max(int(0.95 * len(lat)) - 1, 0)] if lat else None)
        return out
