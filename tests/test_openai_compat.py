"""OpenAI-compatible live client (Groq / Gemini / OpenRouter): verified against an in-process fake server, no network, no key."""
import json, os, threading, pytest
from http.server import BaseHTTPRequestHandler, HTTPServer
from revaware.generation.openai_compat import make_live_client, ping, PROVIDERS
from revaware.generation.llm_runtime import LLMError, InstrumentedClient

MODE = {"m": "ok", "n": 0}


class _H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"]))); MODE["n"] += 1
        assert self.headers["authorization"] == "Bearer FAKEKEY" and body["messages"][0]["role"] == "system"
        if MODE["m"] == "nocredit":
            self.send_response(400); self.end_headers(); self.wfile.write(b'{"error":{"message":"credit balance too low"}}'); return
        if MODE["m"] == "empty":
            out = {"choices": [{"message": {"content": None}}]}
        elif MODE["m"] == "ratelimit" and MODE["n"] % 2 == 1:
            self.send_response(429); self.end_headers(); self.wfile.write(b"{}"); return
        else:
            out = {"choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 1}}
        self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers(); self.wfile.write(json.dumps(out).encode())


@pytest.fixture(scope="module")
def url():
    srv = HTTPServer(("127.0.0.1", 0), _H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "FAKEKEY"); MODE.update(m="ok", n=0)


def test_success_and_token_accounting(url):
    r = make_live_client("groq", base_url=url, rpm=0).complete("sys", "hi")
    assert (r.text, r.input_tokens, r.output_tokens) == ("OK", 7, 1)


def test_ping_fails_fast_when_account_has_no_credit(url):
    MODE["m"] = "nocredit"
    with pytest.raises(LLMError) as e: ping(make_live_client("groq", base_url=url, rpm=0))
    assert e.value.status == 400 and not e.value.retryable


def test_rate_limit_is_retried_and_not_counted_as_failure(url):
    MODE["m"] = "ratelimit"
    ic = InstrumentedClient(make_live_client("groq", base_url=url, rpm=0), max_retries=3, backoff_base=0.01, sleep=lambda s: None)
    assert ic.complete("s", "p").text == "OK" and ic.failures == [] and ic.records[-1]["retries"] == 1


def test_empty_reply_is_an_error_not_a_silent_blank(url):
    MODE["m"] = "empty"
    with pytest.raises(LLMError) as e: make_live_client("groq", base_url=url, rpm=0).complete("s", "p")
    assert e.value.kind == "empty_response"
    ping(make_live_client("groq", base_url=url, rpm=0))          # tolerated by the preflight only


def test_missing_key_and_unknown_provider(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(LLMError): make_live_client("groq")
    with pytest.raises(LLMError): make_live_client("nope")


def test_gemini_accepts_either_key_variable(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False); monkeypatch.setenv("GOOGLE_API_KEY", "x")
    assert make_live_client("gemini").model == PROVIDERS["gemini"]["default_model"]
