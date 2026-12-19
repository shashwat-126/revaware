"""Production server settings (override with environment variables). Sessions are held in memory per worker and persisted to SQLite (WAL),
so a request that reaches a different worker, or a restart, rebuilds the session from the database."""
import os
chdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app")
wsgi_app = "server:app"
bind = "0.0.0.0:" + os.environ.get("PORT", "8000")
workers = int(os.environ.get("WEB_CONCURRENCY", "2"))
threads = int(os.environ.get("GUNICORN_THREADS", "4"))
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "120"))        # live-LLM revisions can take a while
graceful_timeout = 30
accesslog = None                                                 # the application writes one structured JSON line per request itself
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info")
