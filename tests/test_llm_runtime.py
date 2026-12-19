import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from revaware.generation.llm_runtime import RestAnthropicClient, InstrumentedClient, LLMError
from revaware.obs import JsonlLogger


class Server:
    """Local fake Messages API. `plan` is a list consumed one entry per request: int status | 'sleep' | 'garbage' | dict ok-body."""
    def __init__(self, plan):
        outer = self; self.plan, self.requests = list(plan), []
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                n = int(self.headers["content-length"]); outer.requests.append(({k.lower(): v for k, v in self.headers.items()}, json.loads(self.rfile.read(n))))
                step = outer.plan.pop(0) if outer.plan else 200
                if step == "sleep":
                    time.sleep(0.6); return                                    # client has already given up; send nothing
                if step == "garbage": self.send_response(200); self.end_headers(); self.wfile.write(b"not json"); return
                if isinstance(step, int) and step != 200: self.send_response(step); self.end_headers(); self.wfile.write(b"{}"); return
                body = json.dumps({"content": [{"type": "text", "text": '{"state":"value","value":3}'}], "usage": {"input_tokens": 11, "output_tokens": 5}})
                self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers(); self.wfile.write(body.encode())
        ThreadingHTTPServer.daemon_threads = True
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H); self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
    def close(self): self.httpd.shutdown(); self.httpd.server_close()


def client(url, **kw): return RestAnthropicClient("m", api_key="k", base_url=url, timeout=kw.pop("timeout", 0.4), **kw)


def test_rest_client_happy_path_headers_and_usage():
    s = Server([200])
    try:
        r = client(s.url).complete("sys", "hi", 50)
        h, b = s.requests[0]
        assert r.text.startswith("{") and (r.input_tokens, r.output_tokens) == (11, 5)
        assert h["x-api-key"] == "k" and "anthropic-version" in h and b["max_tokens"] == 50 and b["system"] == "sys" and b["temperature"] == 0.0
    finally: s.close()


def test_missing_key_is_an_explicit_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError) as e: RestAnthropicClient("m")
    assert e.value.kind == "no_api_key" and not e.value.retryable


def test_retries_transient_errors_with_backoff_then_succeeds(tmp_path):
    s = Server([500, 429, 200]); sleeps = []
    try:
        c = InstrumentedClient(client(s.url), log_path=str(tmp_path / "l.jsonl"), sleep=sleeps.append, backoff_base=0.5)
        assert c.complete("a", "b").text and len(s.requests) == 3
        assert sleeps == [0.5, 1.0]                                          # exponential, bounded
        rec = c.records[0]; assert rec["retries"] == 2 and rec["outcome"] == "ok" and rec["input_tokens"] == 11
        assert len((tmp_path / "l.jsonl").read_text().splitlines()) == 1
    finally: s.close()


def test_non_retryable_and_exhausted_retries_raise_and_are_counted():
    s = Server([400]); 
    try:
        c = InstrumentedClient(client(s.url), sleep=lambda x: None)
        with pytest.raises(LLMError) as e: c.complete("a", "b")
        assert e.value.kind == "http_400" and len(s.requests) == 1 and c.summary()["api_failures"] == 1
    finally: s.close()
    s = Server([503] * 10)
    try:
        c = InstrumentedClient(client(s.url), max_retries=2, sleep=lambda x: None)
        with pytest.raises(LLMError): c.complete("a", "b")
        assert len(s.requests) == 3 and c.summary()["retries"] == 2          # bounded: 1 try + 2 retries
    finally: s.close()


def test_timeout_and_malformed_body():
    s = Server(["sleep", 200])
    try:
        c = InstrumentedClient(client(s.url, timeout=0.2), max_retries=1, sleep=lambda x: None)
        assert c.complete("a", "b").text and c.records[0]["retries"] == 1      # timeout was retried
    finally: s.close()
    s = Server(["garbage"])
    try:
        c = InstrumentedClient(client(s.url), sleep=lambda x: None)
        with pytest.raises(LLMError) as e: c.complete("a", "b")
        assert e.value.kind == "malformed_response" and len(s.requests) == 1   # not retried
    finally: s.close()


def test_cache_salt_and_validity_logging(tmp_path):
    s = Server([200, 200, 200])
    try:
        mk = lambda salt: InstrumentedClient(client(s.url), cache_dir=str(tmp_path / "c"), salt=salt, validator=lambda sy, t: (json.loads(t).get("state") == "abstain", "not_abstain"))
        c1 = mk("rep0"); c1.complete("a", "b"); c1.complete("a", "b")          # second is a cache hit
        assert (c1.summary()["calls_api"], c1.summary()["calls_cached"]) == (1, 1) and len(s.requests) == 1
        mk("rep1").complete("a", "b")                                          # different salt -> real call
        assert len(s.requests) == 2
        assert c1.summary()["output_valid_rate"] == 0.0 and c1.summary()["invalid_reasons"] == {"not_abstain": 2}
    finally: s.close()


def test_logger_redacts_content_by_default(tmp_path):
    p = tmp_path / "e.jsonl"; lg = JsonlLogger(str(p), "r1")
    lg.event("x", text="secret document", n=3); lg.event("y", span="also secret")
    raw = p.read_text(); assert "secret" not in raw
    rows = [json.loads(l) for l in raw.splitlines()]
    assert [r["seq"] for r in rows] == [1, 2] and rows[0]["text"]["n_chars"] == 15 and rows[0]["n"] == 3
    assert "secret document" in JsonlLogger(str(tmp_path / "f.jsonl"), "r2", redact=False).event("x", text="secret document")["text"]
