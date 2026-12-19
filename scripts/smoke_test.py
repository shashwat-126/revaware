"""Post-deploy smoke test. Usage: python scripts/smoke_test.py --url https://your-host [--key YOUR_KEY]
Checks health, the scenario sets, one full revise cycle on the FAQ scenario, the evidence tab, and (if the server reports auth_enabled) that requests without a key are refused."""
import argparse, json, sys, urllib.error, urllib.request


def call(base, path, body=None, key=None):
    req = urllib.request.Request(base.rstrip("/") + path, data=(json.dumps(body).encode() if body is not None else None), method="POST" if body is not None else "GET")
    req.add_header("Content-Type", "application/json")
    if key: req.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(req, timeout=60) as r: return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        return e.code, {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:8000"); ap.add_argument("--key", default=""); a = ap.parse_args(); ok = True
    def check(name, cond, extra=""):
        nonlocal ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (" " + str(extra) if extra else ""))
    st, h = call(a.url, "/api/health"); check("health", st == 200 and h.get("ok"), h)
    if h.get("auth_enabled"):
        check("requests without a key are refused", call(a.url, "/api/scenarios")[0] == 401)
        if not a.key: print("auth is enabled: pass --key to continue"); sys.exit(2)
    st, cat = call(a.url, "/api/scenarios", key=a.key); sets = {c["set"]: c for c in cat} if st == 200 else {}
    check("scenario sets listed", "natural" in sets and len(sets) >= 3, sorted(sets)[:4])
    st, ses = call(a.url, "/api/session", {"set": "natural", "scenario_id": "nat_faq_01"}, a.key); sid = ses.get("sid")
    st2, rev = call(a.url, f"/api/session/{sid}/revise", {}, a.key) if sid else (0, {})
    acts = {r["action_taken"] for r in rev.get("rows", [])}; stat = {r["final_status"] for r in rev.get("rows", [])}; m = rev.get("metrics", {})
    check("revise ran: some answers retained, some recomputed", st2 == 200 and "retain" in acts and "recompute" in acts, sorted(acts))
    check("cheaper than a full refresh", m.get("tokens_engine", 1e9) < m.get("tokens_full", 0), (m.get("tokens_engine"), m.get("tokens_full")))
    check("conflicting sources go to review", "needs_review" in stat, sorted(stat))
    st, cl = call(a.url, "/api/claims", key=a.key); check("evidence tab served", st == 200 and len(cl.get("text", "")) > 100)
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
