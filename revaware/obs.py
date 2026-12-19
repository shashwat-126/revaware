"""Structured JSONL event log. Document text is NOT logged by default: fields known to carry content are replaced by
{sha, n_chars}. Every event carries run_id and a monotonic sequence number so a log can be audited for gaps."""
from __future__ import annotations
import hashlib, json, os, threading, time
from contextlib import contextmanager
from typing import Optional

CONTENT_FIELDS = {"text", "prompt", "system", "span", "evidence_span", "answer_text", "claims", "query", "question", "response"}


class JsonlLogger:
    def __init__(self, path: Optional[str], run_id: str, redact: bool = True):
        self.path, self.run_id, self.redact, self._seq, self._lock = path, run_id, redact, 0, threading.Lock()
        if path: os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def _clean(self, k, v):
        if self.redact and k in CONTENT_FIELDS and v not in (None, ""):
            s = v if isinstance(v, str) else json.dumps(v, sort_keys=True, default=str)
            return {"sha": hashlib.sha256(s.encode()).hexdigest()[:12], "n_chars": len(s)}
        return v

    def event(self, event_name: str, /, **fields) -> dict:
        with self._lock:
            self._seq += 1
            rec = {"run_id": self.run_id, "seq": self._seq, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event_name,
                   **{k: self._clean(k, v) for k, v in fields.items()}}
            if self.path:
                with open(self.path, "a") as fh: fh.write(json.dumps(rec, default=str) + "\n")
        return rec

    @contextmanager
    def timed(self, event_name: str, /, **fields):
        t0 = time.perf_counter()
        try:
            yield
            self.event(event_name, duration_s=round(time.perf_counter() - t0, 6), status="ok", **fields)
        except Exception as e:
            self.event(event_name, duration_s=round(time.perf_counter() - t0, 6), status="error", error=type(e).__name__, **fields)
            raise


NULL = JsonlLogger(None, "null")
