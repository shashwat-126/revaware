"""Live-LLM access for providers that expose an OpenAI-compatible /chat/completions endpoint (Groq, Google Gemini,
OpenRouter) plus Anthropic, behind one factory. Pure urllib (no SDK). Failures raise ``LLMError`` and are counted by
``InstrumentedClient``; nothing is hidden. One provider and one model per run: the model id is recorded in every report."""
from __future__ import annotations
import json, os, socket, threading, time, urllib.error, urllib.request
from typing import Optional

from .llm_client import LLMClient, LLMResponse
from .llm_runtime import LLMError, RestAnthropicClient

# Free tiers change often: check each provider's console for current limits and model names.
# rpm = our own conservative client-side throttle (requests per minute); override with --rpm.
PROVIDERS = {
    "groq": dict(base_url="https://api.groq.com/openai/v1", env=("GROQ_API_KEY",), rpm=20, default_model="openai/gpt-oss-120b"),
    "gemini": dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai", env=("GEMINI_API_KEY", "GOOGLE_API_KEY"), rpm=8,
                   default_model="gemini-2.5-flash"),
    "openrouter": dict(base_url="https://openrouter.ai/api/v1", env=("OPENROUTER_API_KEY",), rpm=12, default_model="openai/gpt-oss-20b:free"),
}
LIVE_CLIENTS = ("anthropic",) + tuple(PROVIDERS)


class RestOpenAICompatClient(LLMClient):
    def __init__(self, model: str, base_url: str, key_env=("OPENAI_API_KEY",), api_key: Optional[str] = None, timeout: float = 60.0,
                 temperature: Optional[float] = 0.0, rpm: float = 0):
        self.model, self.temperature, self.timeout = model, temperature, timeout
        self.base_url = base_url.rstrip("/")
        self._key = api_key or next((os.environ[k] for k in key_env if os.environ.get(k)), None)
        if not self._key:
            raise LLMError("no_api_key", False, detail="set " + " or ".join(key_env))
        self.min_interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._lock, self._next = threading.Lock(), 0.0

    def _throttle(self) -> None:
        if not self.min_interval:
            return
        with self._lock:
            now = time.monotonic()
            if self._next > now:
                time.sleep(self._next - now); now = time.monotonic()
            self._next = now + self.min_interval

    def complete(self, system: str, prompt: str, max_tokens: int = 800) -> LLMResponse:
        self._throttle()
        body = {"model": self.model, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                     headers={"content-type": "application/json", "authorization": "Bearer " + self._key, "User-Agent": "revision-aware-rag/1.0", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode("utf-8", "replace")[:300].replace("\n", " ")
            except Exception:
                detail = ""
            if e.code == 429:                                   # honour a short Retry-After, then let the caller's backoff retry
                try:
                    ra = float(e.headers.get("retry-after", ""))
                    if 0 < ra <= 90: time.sleep(ra)
                except (TypeError, ValueError):
                    pass
            raise LLMError(f"http_{e.code}", e.code in (408, 409, 429) or e.code >= 500, e.code, detail) from None
        except (socket.timeout, TimeoutError):
            raise LLMError("timeout", True) from None
        except urllib.error.URLError as e:
            raise LLMError("timeout" if isinstance(e.reason, (socket.timeout, TimeoutError)) else "network", True, detail=str(e.reason)) from None
        try:
            d = json.loads(raw)
            text = d["choices"][0]["message"].get("content") or ""
            u = d.get("usage") or {}
            have_usage = "prompt_tokens" in u and "completion_tokens" in u     # else fall back to a word count and say so
            tin = int(u.get("prompt_tokens", len((system + prompt).split())))
            tout = int(u.get("completion_tokens", len(text.split())))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise LLMError("malformed_response", False) from None
        if not text.strip():                                    # e.g. a reasoning model spent the whole token budget thinking
            fr = (d.get("choices") or [{}])[0].get("finish_reason")
            raise LLMError("empty_response", False, detail=f"no text returned; finish_reason={fr!r}; usage={u}; raise max_tokens or use a non-reasoning model")
        return LLMResponse(text, tin, tout, usage_source="measured" if have_usage else "estimated")


def make_live_client(provider: str, model: Optional[str] = None, timeout: float = 60.0, temperature: Optional[float] = 0.0,
                     rpm: Optional[float] = None, base_url: Optional[str] = None) -> LLMClient:
    if provider == "anthropic":
        return RestAnthropicClient(model or "claude-haiku-4-5-20251001", timeout=timeout, temperature=temperature)
    if provider not in PROVIDERS:
        raise LLMError("unknown_provider", False, detail=f"{provider!r}; choose from {LIVE_CLIENTS}")
    p = PROVIDERS[provider]
    return RestOpenAICompatClient(model or p["default_model"], base_url or p["base_url"], p["env"], timeout=timeout,
                                  temperature=temperature, rpm=p["rpm"] if rpm is None else rpm)


def ping(client: LLMClient) -> None:
    """One tiny call before a long run so a bad key / no credits / wrong model stops the run immediately, not after 400 failed calls.
    An empty reply is tolerated here (reasoning models); every other failure raises."""
    try:
        client.complete("Reply with the single word OK.", "ping", max_tokens=64)
    except LLMError as e:
        if e.kind != "empty_response":
            raise
