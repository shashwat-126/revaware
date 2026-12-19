"""Session-cookie authentication for the web interface (landing page -> login -> application).

* Access keys come from REVAWARE_API_KEYS (comma separated). If none is configured, authentication is off (local development).
* A browser signs in once at /login; a signed, HttpOnly, SameSite=Lax session cookie then authorises the pages and the /api routes.
  Programs may still send the key in the X-API-Key header or as a bearer token.
* Failed sign-ins are rate limited per client address; keys are compared in constant time; only whitelisted redirect targets are accepted.
* The cookie secret comes from REVAWARE_SECRET, or is derived from the configured keys, so that every gunicorn worker agrees on it.
"""
import collections, hashlib, hmac, os, re, time
from flask import jsonify, redirect, request, send_from_directory, session

LIFETIME = int(os.environ.get("REVAWARE_SESSION_SECONDS", str(8 * 3600)))
MAX_FAILS, WINDOW = 8, 300
NEXT_OK = {"/app", "/genai"}
_fails = collections.defaultdict(collections.deque)


def keys() -> list:
    return [k.strip() for k in os.environ.get("REVAWARE_API_KEYS", "").split(",") if k.strip()]


def auth_required() -> bool:
    return bool(keys())


def key_ok(token: str) -> bool:
    token = (token or "").encode()
    return any(hmac.compare_digest(token, k.encode()) for k in keys())


def header_token() -> str:
    h = request.headers.get("Authorization", "")
    return request.headers.get("X-API-Key") or (h[7:] if h.startswith("Bearer ") else "")


def is_authenticated() -> bool:
    if not auth_required(): return True
    if session.get("ok") and time.time() - float(session.get("t", 0)) < LIFETIME: return True
    return key_ok(header_token())


def cookie_authenticated() -> bool:
    return bool(auth_required() and session.get("ok") and time.time() - float(session.get("t", 0)) < LIFETIME)


def _client() -> str:
    return (request.headers.get("X-Forwarded-For", "").split(",")[0].strip() or request.remote_addr or "?")


def _blocked(ip: str) -> int:
    q = _fails[ip]; now = time.time()
    while q and now - q[0] > WINDOW: q.popleft()
    return int(WINDOW - (now - q[0])) if len(q) >= MAX_FAILS else 0


def register(app, static_dir: str) -> None:
    secret = os.environ.get("REVAWARE_SECRET") or hashlib.sha256(("revaware-session|" + ",".join(keys())).encode()).hexdigest()
    app.secret_key = secret
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_NAME="revaware_session",
                      SESSION_COOKIE_SECURE=os.environ.get("REVAWARE_COOKIE_SECURE", "0") == "1", PERMANENT_SESSION_LIFETIME=LIFETIME)

    @app.get("/login")
    def login_page():
        if auth_required() and cookie_authenticated(): return redirect("/app")
        return send_from_directory(static_dir, "login.html")

    @app.get("/auth/status")
    def status():
        return jsonify(auth_required=auth_required(), authenticated=is_authenticated(), user=session.get("u") if cookie_authenticated() else None)

    @app.post("/auth/login")
    def login():
        ip = _client(); wait = _blocked(ip)
        if wait: return jsonify(ok=False, error=f"Too many attempts. Try again in {wait} seconds."), 429
        d = request.get_json(silent=True) or {}
        if not auth_required():
            return jsonify(ok=True, next="/app")
        if not key_ok(str(d.get("key", ""))):
            _fails[ip].append(time.time()); return jsonify(ok=False, error="That access key is not valid."), 401
        name = re.sub(r"[^\w .@-]", "", str(d.get("name", ""))).strip()[:40] or "Guest"
        _fails.pop(ip, None); session.clear(); session.permanent = True; session.update(ok=True, t=time.time(), u=name)
        nxt = d.get("next"); return jsonify(ok=True, user=name, next=nxt if nxt in NEXT_OK else "/app")

    @app.post("/auth/logout")
    def logout():
        session.clear(); return jsonify(ok=True)
