"""Deployment files are consistent, ship no secrets, and the packaged app passes the smoke test under gunicorn."""
import os, re, subprocess, sys, time, urllib.request
import pytest
ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_gunicorn_config_and_dockerfile_reference_existing_paths():
    ns = {}; exec(open(os.path.join(ROOT, "gunicorn.conf.py")).read(), {"__file__": os.path.join(ROOT, "gunicorn.conf.py")}, ns)
    assert ns["wsgi_app"] == "server:app" and os.path.exists(os.path.join(ns["chdir"], "server.py")) and ns["timeout"] >= 60
    for line in open(os.path.join(ROOT, "Dockerfile")):
        m = re.match(r"COPY\s+(\S+)\s+\S+", line)
        if m: assert os.path.exists(os.path.join(ROOT, m.group(1))), m.group(1)


def test_no_secrets_in_shipped_config():
    for f in (".env.example", "docker-compose.yml", "render.yaml", "Dockerfile", "deploy/Caddyfile"):
        assert not re.search(r"gsk_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{20,}", open(os.path.join(ROOT, f)).read()), f
    assert ".env" in open(os.path.join(ROOT, ".dockerignore")).read().split() and ".env" in open(os.path.join(ROOT, ".gitignore")).read().split()


def test_render_blueprint_asks_for_the_key_and_generates_the_cookie_secret():
    t = open(os.path.join(ROOT, "render.yaml")).read()
    assert "REVAWARE_API_KEYS" in t and "sync: false" in t and "generateValue: true" in t and "healthCheckPath: /api/health" in t


def test_smoke_test_against_a_real_gunicorn_process(tmp_path):
    pytest.importorskip("gunicorn")
    port = "8791"; env = dict(os.environ, PORT=port, REVAWARE_DB=str(tmp_path / "g.db"), REVAWARE_API_KEYS="k1", WEB_CONCURRENCY="2")
    p = subprocess.Popen([sys.executable, "-m", "gunicorn", "-c", os.path.join(ROOT, "gunicorn.conf.py")], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1); break
            except Exception: time.sleep(0.5)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts/smoke_test.py"), "--url", f"http://127.0.0.1:{port}", "--key", "k1"], capture_output=True, text=True)
        assert r.returncode == 0 and "ALL CHECKS PASSED" in r.stdout, r.stdout[-600:]
        assert subprocess.run([sys.executable, os.path.join(ROOT, "scripts/smoke_test.py"), "--url", f"http://127.0.0.1:{port}"], capture_output=True, text=True).returncode == 2
    finally:
        p.terminate(); p.wait(timeout=10)
