"""Phase 6: durable state in SQLite (WAL) behind a small interface. Stores what is needed to REBUILD a session deterministically
(documents, questions, gold, meta, revised flag, result) plus an append-only audit trail. One connection per thread (WAL allows concurrent
readers during a write); busy_timeout and BEGIN IMMEDIATE avoid 'database is locked' under concurrent writers."""
from __future__ import annotations
import json, os, sqlite3, threading, time
from typing import Dict, List, Optional


class SQLiteStore:
    def __init__(self, path: str):
        self.path = path; self._tl = threading.local()
        if path != ":memory:": os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        c = self._c(); c.executescript("""
            CREATE TABLE IF NOT EXISTS sessions(sid TEXT PRIMARY KEY, created REAL NOT NULL, updated REAL NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, sid TEXT NOT NULL, ts REAL NOT NULL, qid TEXT, record TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS audit_sid ON audit(sid);""")

    def _c(self) -> sqlite3.Connection:
        c = getattr(self._tl, "c", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            c.execute("PRAGMA busy_timeout=30000"); c.execute("PRAGMA journal_mode=WAL"); c.execute("PRAGMA synchronous=NORMAL"); self._tl.c = c
        return c

    def journal_mode(self) -> str: return self._c().execute("PRAGMA journal_mode").fetchone()[0]

    def put_session(self, sid: str, payload: Dict) -> None:
        c = self._c(); now = time.time(); c.execute("BEGIN IMMEDIATE")
        try:
            c.execute("INSERT INTO sessions(sid,created,updated,payload) VALUES(?,?,?,?) ON CONFLICT(sid) DO UPDATE SET updated=excluded.updated,payload=excluded.payload",
                      (sid, now, now, json.dumps(payload))); c.execute("COMMIT")
        except Exception: c.execute("ROLLBACK"); raise

    def get_session(self, sid: str) -> Optional[Dict]:
        r = self._c().execute("SELECT payload FROM sessions WHERE sid=?", (sid,)).fetchone(); return json.loads(r[0]) if r else None

    def delete_session(self, sid: str) -> None:
        c = self._c(); c.execute("BEGIN IMMEDIATE"); c.execute("DELETE FROM sessions WHERE sid=?", (sid,)); c.execute("DELETE FROM audit WHERE sid=?", (sid,)); c.execute("COMMIT")

    def append_audit(self, sid: str, records: List[Dict]) -> None:
        c = self._c(); now = time.time(); c.execute("BEGIN IMMEDIATE")
        try:
            c.executemany("INSERT INTO audit(sid,ts,qid,record) VALUES(?,?,?,?)", [(sid, now, r.get("qid"), json.dumps(r)) for r in records]); c.execute("COMMIT")
        except Exception: c.execute("ROLLBACK"); raise

    def audit(self, sid: str) -> List[Dict]:
        return [json.loads(r[0]) for r in self._c().execute("SELECT record FROM audit WHERE sid=? ORDER BY id", (sid,))]

    def count_sessions(self) -> int: return self._c().execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
