"""Bounded retry with exponential backoff around any LLMClient (transient errors only)."""
from __future__ import annotations
import time
from collections import Counter

from .llm_client import LLMClient, LLMResponse

TRANSIENT = (TimeoutError, ConnectionError, OSError)


class ResilientClient(LLMClient):
    def __init__(self, inner: LLMClient, max_retries: int = 2, backoff_s: float = 1.0, max_backoff_s: float = 30.0,
                 sleep=time.sleep, retry_on=TRANSIENT):
        self.inner, self.max_retries, self.backoff_s, self.max_backoff_s = inner, max_retries, backoff_s, max_backoff_s
        self._sleep, self.retry_on = sleep, retry_on
        self.model = inner.model
        self.stats = Counter()

    def complete(self, system, prompt, max_tokens=800) -> LLMResponse:
        last = None
        for i in range(self.max_retries + 1):
            self.stats["attempts"] += 1
            try:
                r = self.inner.complete(system, prompt, max_tokens)
                if i: self.stats["recovered_after_retry"] += 1
                return r
            except self.retry_on as e:               # transient: retry with bounded backoff
                last = e; self.stats[f"transient:{type(e).__name__}"] += 1
                if i < self.max_retries:
                    self.stats["retries"] += 1
                    self._sleep(min(self.backoff_s * (2 ** i), self.max_backoff_s))
            except Exception:                         # non-transient: surface immediately, never retried
                self.stats["non_transient_errors"] += 1
                raise
        self.stats["gave_up"] += 1
        raise RuntimeError(f"model call failed after {self.max_retries + 1} attempts: {last!r}") from last
