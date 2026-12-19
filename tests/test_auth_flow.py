"""Landing page -> login -> application: public pages, protected pages and API, cookie session, rate limit, CSRF guard."""
import os, sys
import pytest
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "app")); sys.path.insert(0, ROOT)
KEY = "unit-test-key"


@pytest.fixture()
def server(monkeypatch, tmp_path):
    import server as srv, auth
    from revaware.engine.sqlite_store import SQLiteStore
    monkeypatch.setattr(srv, "_STORE", SQLiteStore(str(tmp_path / "t.db"))); monkeypatch.setattr(srv, "_LLM", None); monkeypatch.setattr(srv, "_LLM_ERR", None)
    srv._sessions.clear(); auth._fails.clear()
    return srv


@pytest.fixture()
def secured(server, monkeypatch):
    monkeypatch.setenv("REVAWARE_API_KEYS", KEY); return server.app.test_client()


@pytest.fixture()
def open_client(server, monkeypatch):
    monkeypatch.delenv("REVAWARE_API_KEYS", raising=False); return server.app.test_client()


def login(c, key=KEY, **kw):
    return c.post("/auth/login", json=dict(key=key, **kw))


def test_landing_and_login_pages_are_public_and_try_now_leads_to_login(secured):
    r = secured.get("/"); assert r.status_code == 200 and b"Try now" in r.data and b'href="/login"' in r.data
    assert secured.get("/login").status_code == 200 and b"Access key" in secured.get("/login").data
    assert secured.get("/static/img/architecture.png").status_code == 200


def test_application_and_api_are_protected_until_signed_in(secured):
    r = secured.get("/app"); assert r.status_code == 302 and "/login?next=/app" in r.headers["Location"]
    assert secured.get("/static/index.html").status_code == 302 and secured.get("/genai").status_code == 302
    assert secured.get("/api/scenarios").status_code == 401 and secured.post("/api/session", json={}).status_code == 401
    assert secured.get("/api/health").status_code == 200 and secured.get("/").status_code == 200


def test_wrong_key_is_refused_and_right_key_opens_the_application(secured):
    assert login(secured, "nope").status_code == 401
    r = login(secured, name="Asha <b>"); j = r.get_json(); assert r.status_code == 200 and j["ok"] and j["next"] == "/app" and "<" not in j["user"]
    cookie = r.headers.get("Set-Cookie", ""); assert "HttpOnly" in cookie and "SameSite=Lax" in cookie
    assert secured.get("/app").status_code == 200 and secured.get("/api/scenarios").status_code == 200
    st = secured.get("/auth/status").get_json(); assert st["authenticated"] and st["user"].startswith("Asha")
    assert secured.get("/login").status_code == 302                       # already signed in -> straight to the application


def test_header_key_still_works_for_programs_and_logout_closes_the_session(secured):
    assert secured.get("/api/scenarios", headers={"X-API-Key": KEY}).status_code == 200 and secured.get("/api/scenarios", headers={"Authorization": "Bearer " + KEY}).status_code == 200
    login(secured); assert secured.get("/app").status_code == 200
    assert secured.post("/auth/logout").status_code == 200 and secured.get("/app").status_code == 302 and secured.get("/api/scenarios").status_code == 401


def test_failed_sign_ins_are_rate_limited(secured):
    codes = [login(secured, "bad").status_code for _ in range(10)]
    assert codes[:8] == [401] * 8 and codes[8:] == [429, 429]
    assert login(secured).status_code == 429                              # even the right key waits out the window


def test_redirect_target_is_whitelisted(secured):
    assert login(secured, next="https://evil.example/").get_json()["next"] == "/app"
    secured.post("/auth/logout"); assert login(secured, next="/genai").get_json()["next"] == "/genai"


def test_cookie_authenticated_writes_from_another_site_are_refused(secured):
    login(secured)
    assert secured.post("/api/session", json=dict(set="natural", scenario_id="nat_faq_01"), headers={"Origin": "https://evil.example"}).status_code == 403
    assert secured.post("/api/session", json=dict(set="natural", scenario_id="nat_faq_01"), headers={"Origin": "http://localhost"}).status_code == 200


def test_without_configured_keys_the_application_is_open(open_client):
    assert open_client.get("/app").status_code == 200 and open_client.get("/api/scenarios").status_code == 200
    s = open_client.get("/auth/status").get_json(); assert s["auth_required"] is False and s["authenticated"] is True
