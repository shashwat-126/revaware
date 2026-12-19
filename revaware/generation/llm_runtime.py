"""Production-style LLM access: REST client (no SDK needed), bounded retries with backoff, timeouts, disk cache,
per-call structured records (model, prompt hash, settings, tokens, latency, retries, validity). Nothing here is hidden:
failures raise to the caller after the retry budget is spent and are counted in ``summary()``."""
from __future__ import annotations
import hashlib, json, os, socket, threading, time, urllib.error, urllib.request
from typing import Callable, Dict, List, Optional, Tuple

from .llm_client import LLMClient, LLMResponse


class LLMError(Exception):
    def __init__(self, kind: str, retryable: bool, status: Optional[int] = None, detail: str = ""):
        super().__init__(f"{kind} status={status} {detail}".strip())
        self.kind, self.retryable, self.status = kind, retryable, status


class RestAnthropicClient(LLMClient):
    """Minimal Messages-API client over urllib. ``temperature=None`` omits the parameter (some models reject it)."""
    def __init__(self, model: str = "claude-haiku-4-5-20251001", api_key: Optional[str] = None, base_url: str = "https://api.anthropic.com",
                 timeout: float = 60.0, temperature: Optional[float] = 0.0, api_version: str = "2023-06-01"):
        self.model, self.temperature, self.timeout = model, temperature, timeout
        self.base_url, self.api_version = base_url.rstrip("/"), api_version
        self._key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self._key:
            raise LLMError("no_api_key", False, detail="set ANTHROPIC_API_KEY")

    def complete(self, system: str, prompt: str, max_tokens: int = 800) -> LLMResponse:
        body = {"model": self.model, "max_tokens": max_tokens, "system": system, "messages": [{"role": "user", "content": prompt}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        req = urllib.request.Request(self.base_url + "/v1/messages", data=json.dumps(body).encode(), method="POST",
                                     headers={"content-type": "application/json", "x-api-key": self._key, "anthropic-version": self.api_version})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            raise LLMError(f"http_{e.code}", e.code in (408, 409, 429) or e.code >= 500, e.code) from None
        except (socket.timeout, TimeoutError):
            raise LLMError("timeout", True) from None
        except urllib.error.URLError as e:
            raise LLMError("timeout" if isinstance(e.reason, (socket.timeout, TimeoutError)) else "network", True, detail=str(e.reason)) from None
        try:
            d = json.loads(raw)
            text = "".join(b.get("text", "") for b in d["content"] if b.get("type") == "text")
            return LLMResponse(text, int(d["usage"]["input_tokens"]), int(d["usage"]["output_tokens"]), usage_source="measured")
        except (ValueError, KeyError, TypeError):
            raise LLMError("malformed_response", False) from None


def _sha(*parts) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def _pct(xs: List[float], p: float) -> float:
    if not xs: return float("nan")
    xs = sorted(xs); i = (len(xs) - 1) * p; lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


class InstrumentedClient(LLMClient):
    """Wraps any LLMClient with retries, caching and call records. ``validator(system, text) -> (ok, reason)`` lets the
    caller log structured-output validity per call. ``salt`` separates repetitions in the cache."""
    def __init__(self, inner: LLMClient, cache_dir: Optional[str] = None, log_path: Optional[str] = None, max_retries: int = 3,
                 backoff_base: float = 0.5, backoff_cap: float = 8.0, sleep: Callable[[float], None] = time.sleep, salt: str = "",
                 prompt_version: str = "v1", validator: Optional[Callable[[str, str], Tuple[bool, str]]] = None, logger=None):
        self.inner, self.model = inner, getattr(inner, "model", "?")
        self.temperature = getattr(inner, "temperature", None)
        self.cache_dir, self.log_path, self.max_retries = cache_dir, log_path, max_retries
        self.backoff_base, self.backoff_cap, self.sleep = backoff_base, backoff_cap, sleep
        self.salt, self.prompt_version, self.validator, self.logger = salt, prompt_version, validator, logger
        self.records: List[Dict] = []
        self._lock = threading.Lock()
        for d in (cache_dir, os.path.dirname(log_path) if log_path else None):
            if d: os.makedirs(d, exist_ok=True)

    # --- compatibility with the existing experiment code (exp9 meta)
    @property
    def failures(self) -> List[str]:
        return [r["error"] for r in self.records if r["outcome"] != "ok"]

    @property
    def hits(self) -> int: return sum(r["cached"] for r in self.records)

    @property
    def misses(self) -> int: return sum(not r["cached"] for r in self.records)

    def _emit(self, rec: Dict) -> None:
        with self._lock:
            self.records.append(rec)
            if self.log_path:
                with open(self.log_path, "a") as fh: fh.write(json.dumps(rec) + "\n")
        if self.logger: self.logger.event("llm_call", **{k: v for k, v in rec.items() if k != "error"}, error=rec["error"])

    def complete(self, system: str, prompt: str, max_tokens: int = 800) -> LLMResponse:
        key = _sha(self.model, self.temperature, system, prompt, max_tokens, self.salt)
        base = dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), model=self.model, temperature=self.temperature, max_tokens=max_tokens,
                    prompt_version=self.prompt_version, system_sha=_sha(system), prompt_sha=_sha(prompt), salt=self.salt)
        path = os.path.join(self.cache_dir, key + ".json") if self.cache_dir else None
        if path and os.path.exists(path):
            d = json.load(open(path)); ok, why = self._validate(system, d["text"])
            self._emit({**base, "cached": True, "attempts": 0, "retries": 0, "latency_s": 0.0, "input_tokens": d["in"], "output_tokens": d["out"],
                        "outcome": "ok", "error": "", "output_valid": ok, "invalid_reason": why})
            return LLMResponse(d["text"], d["in"], d["out"], True, d.get("src", "estimated"))   # pre-Phase-1 entries: provenance unknown -> "estimated"
        t_all = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                r = self.inner.complete(system, prompt, max_tokens); break
            except LLMError as e:
                if not e.retryable or attempt == self.max_retries:
                    self._emit({**base, "cached": False, "attempts": attempt + 1, "retries": attempt, "latency_s": time.perf_counter() - t_all,
                                "input_tokens": 0, "output_tokens": 0, "outcome": f"error:{e.kind}", "error": str(e), "output_valid": False, "invalid_reason": e.kind})
                    raise
                self.sleep(min(self.backoff_cap, self.backoff_base * 2 ** attempt))
            except Exception as e:                       # unknown failure: recorded, never retried blindly
                self._emit({**base, "cached": False, "attempts": attempt + 1, "retries": attempt, "latency_s": time.perf_counter() - t_all,
                            "input_tokens": 0, "output_tokens": 0, "outcome": f"error:{type(e).__name__}", "error": repr(e), "output_valid": False, "invalid_reason": "exception"})
                raise
        ok, why = self._validate(system, r.text)
        self._emit({**base, "cached": False, "attempts": attempt + 1, "retries": attempt, "latency_s": time.perf_counter() - t_all,
                    "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "outcome": "ok", "error": "", "output_valid": ok, "invalid_reason": why})
        if path:
            tmp = path + ".tmp"; json.dump({"text": r.text, "in": r.input_tokens, "out": r.output_tokens, "src": r.usage_source}, open(tmp, "w")); os.replace(tmp, path)
        return r

    def _validate(self, system: str, text: str) -> Tuple[bool, str]:
        return self.validator(system, text) if self.validator else (True, "")

    def summary(self, price_in_per_mtok: Optional[float] = None, price_out_per_mtok: Optional[float] = None) -> Dict:
        api = [r for r in self.records if not r["cached"]]; ok = [r for r in api if r["outcome"] == "ok"]
        lat = [r["latency_s"] for r in ok]
        s = dict(model=self.model, temperature=self.temperature, prompt_version=self.prompt_version, calls_total=len(self.records),
                 calls_api=len(api), calls_cached=len(self.records) - len(api), api_failures=len(api) - len(ok),
                 api_failure_rate=(len(api) - len(ok)) / len(api) if api else 0.0, retries=sum(r["retries"] for r in api),
                 input_tokens=sum(r["input_tokens"] for r in ok), output_tokens=sum(r["output_tokens"] for r in ok),
                 latency_p50_s=_pct(lat, .5), latency_p95_s=_pct(lat, .95),
                 output_valid_rate=(sum(r["output_valid"] for r in self.records if r["outcome"] == "ok") / max(sum(r["outcome"] == "ok" for r in self.records), 1)),
                 failure_kinds={k: sum(r["outcome"] == k for r in api) for k in {r["outcome"] for r in api if r["outcome"] != "ok"}},
                 invalid_reasons={k: sum(r["invalid_reason"] == k for r in self.records) for k in {r["invalid_reason"] for r in self.records if r["invalid_reason"] and r["outcome"] == "ok"}})
        if price_in_per_mtok is not None and price_out_per_mtok is not None:
            s["estimated_cost_usd"] = s["input_tokens"] / 1e6 * price_in_per_mtok + s["output_tokens"] / 1e6 * price_out_per_mtok
        return s
