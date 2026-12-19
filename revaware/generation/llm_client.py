"""LLM access with on-disk response caching. Offline runs never touch this module."""
from __future__ import annotations
import hashlib, json, os
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cached: bool = False
    usage_source: str = "estimated"   # "measured" only when the provider reported usage; mocks / fallbacks stay "estimated"


class LLMClient:
    model = "none"
    def complete(self, system: str, prompt: str, max_tokens: int = 800) -> LLMResponse:
        raise NotImplementedError


class MockLLMClient(LLMClient):
    """Deterministic stand-in for tests: calls fn(system, prompt) -> text."""
    model = "mock"
    def __init__(self, fn):
        self.fn = fn
    def complete(self, system, prompt, max_tokens=800):
        t = self.fn(system, prompt)
        return LLMResponse(t, len((system + prompt).split()), len(t.split()))


class AnthropicClient(LLMClient):  # pragma: no cover - needs network + key
    def __init__(self, model: str = "claude-sonnet-5-5"):
        import anthropic
        self.client, self.model = anthropic.Anthropic(), model

    def complete(self, system, prompt, max_tokens=800):
        r = self.client.messages.create(model=self.model, max_tokens=max_tokens,
                                        system=system, messages=[{"role": "user", "content": prompt}])
        return LLMResponse("".join(b.text for b in r.content if b.type == "text"),
                           r.usage.input_tokens, r.usage.output_tokens, usage_source="measured")

class CachedLLMClient(LLMClient):
    """Disk cache keyed by (model, system, prompt, max_tokens). API failures are logged, not hidden."""
    def __init__(self, inner: LLMClient, cache_dir: str = "outputs/llm_cache"):
        self.inner, self.dir = inner, cache_dir
        self.model = inner.model
        self.failures = []
        self.hits = self.misses = 0
        os.makedirs(cache_dir, exist_ok=True)

    def complete(self, system, prompt, max_tokens=800):
        h = hashlib.sha256(json.dumps([self.model, system, prompt, max_tokens]).encode()).hexdigest()
        p = os.path.join(self.dir, h + ".json")
        if os.path.exists(p):
            d = json.load(open(p)); self.hits += 1
            # cache entries written before Phase 1 have no "src": their usage provenance is unknown -> "estimated" (conservative)
            return LLMResponse(d["text"], d["in"], d["out"], True, d.get("src", "estimated"))
        try:
            r = self.inner.complete(system, prompt, max_tokens)
        except Exception as e:  # logged and surfaced to the caller
            self.failures.append(repr(e)); raise
        self.misses += 1
        json.dump({"text": r.text, "in": r.input_tokens, "out": r.output_tokens, "src": r.usage_source}, open(p, "w"))
        return r
