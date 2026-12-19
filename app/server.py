"""Demo server for revision-aware RAG (revaware).

Run:  python app/server.py            ->  http://127.0.0.1:8000
Offline by design (no CDN, no API key): the UpdateEngine runs the deterministic pipeline. Everything the page shows
comes from the real engine objects (answers, audit records, graphs, cost meter); nothing is mocked.
"""
from __future__ import annotations
import argparse, copy, difflib, glob, json, os, re, sys, threading, types, uuid
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

from flask import redirect, Flask, jsonify, request, send_from_directory          # noqa: E402

from revaware.engine.update_engine import UpdateEngine, InvalidRevision, validate_documents   # noqa: E402
from revaware.experiments.context import Context                       # noqa: E402
from revaware.extraction.pipeline import Extractor                      # noqa: E402
from revaware.ingestion.version_store import Corpus                     # noqa: E402

SETS = OrderedDict([
    ("natural", ("Natural pilot (10 scenarios)", "data/scenarios/natural")),
    ("natural_heldout", ("Natural held-out (9)", "data/scenarios/natural_heldout")),
    ("natural_external", ("Natural external (6)", "data/scenarios/natural_external")),
    ("external_domain", ("External domain: clinic (6)", "data/scenarios/external_domain")),
    ("pilot", ("Synthetic pilot (30)", "data/scenarios/pilot")),
])
MAX_SESSIONS = 60
import hmac, logging, time as _time
from urllib.parse import urlparse
from werkzeug.middleware.proxy_fix import ProxyFix
import auth
from revaware.engine.sqlite_store import SQLiteStore
_STORE = SQLiteStore(os.environ.get("REVAWARE_DB", os.path.join(ROOT, "outputs", "state", "sessions.sqlite3")))
_log = logging.getLogger("revaware.access")
if not _log.handlers:
    _h = logging.StreamHandler(); _h.setFormatter(logging.Formatter("%(message)s")); _log.addHandler(_h); _log.setLevel(logging.INFO)
EVALSET_LIMIT = 40

app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="/static")
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)          # correct client address and https detection behind Render / a reverse proxy
auth.register(app, app.static_folder)
_sessions: "OrderedDict[str, dict]" = OrderedDict()
_lock = threading.RLock()
_evalcache: dict = {}


# ------------------------------------------------------------------------------------------------ scenarios
def _load_set(name: str):
    label, rel = SETS[name]
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, rel, "*.json"))):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if "documents" in d and "v1" in d["documents"] and "v2" in d["documents"] and d.get("queries"):
            out.append(d)
    return out


def _find(set_name: str, sid: str):
    if set_name not in SETS:
        raise KeyError(f"unknown set {set_name}")
    for d in _load_set(set_name):
        if d["scenario_id"] == sid:
            return d
    raise KeyError(f"unknown scenario {sid}")


# ------------------------------------------------------------------------------------------------ helpers
def unit_map(engine: UpdateEngine, *doc_sets) -> dict:
    """key -> unit, from a throwaway extraction (display only). Derived keys inherit their first operand's unit."""
    out = {}
    try:
        ex = Extractor(engine.cfg.reader_level)
        for docs in doc_sets:
            ext = ex.corpus(Corpus.from_docs("u", docs))
            for f in ext.facts:
                out.setdefault(f.key, f.unit)
            for r in ext.rules:
                for o in r.operands:
                    u = out.get(f"{o}|{r.relation}")
                    if u:
                        out.setdefault(r.key, u)
    except Exception:
        pass
    return out


_NUMLIKE = re.compile(r"\d|\$|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|hundred|thousand)\b", re.I)


def extraction_json(engine: UpdateEngine, docs: dict) -> dict:
    """What the (offline) extractor understood from these documents: facts, rules, and sentences that contain a number
    but matched nothing. Shown so a viewer can see WHY an answer abstains or why a reworded sentence looks like a deletion."""
    try:
        corp = Corpus.from_docs("x", docs)
        ext = Extractor(engine.cfg.reader_level).corpus(corp)
        spans = [f.evidence_span for f in ext.facts] + [r.evidence_span for r in ext.rules]
        facts = [dict(entity=f.entity, relation=f.relation, value=f.value, unit=f.unit, scope=f.scope, span=f.evidence_span) for f in ext.facts]
        rules = [dict(target=r.target_entity, relation=r.relation, op=r.op, operands=list(r.operands), span=r.evidence_span) for r in ext.rules]
        unparsed = []
        for ch in corp.chunk_list():
            for sent in re.split(r"(?<=[.!?])\s+|\n+", ch.text):
                s = sent.strip()
                if not s or s.startswith("#") or not _NUMLIKE.search(s):
                    continue
                if not any(sp and (sp in s or s in sp) for sp in spans):
                    unparsed.append(s[:220])
        return dict(facts=facts, rules=rules, unparsed=unparsed[:25])
    except Exception as e:
        return dict(facts=[], rules=[], unparsed=[], error=f"{type(e).__name__}: {e}")


def provenance(items) -> dict:
    ann, adj, split = set(), False, {}
    for d in items:
        a = d.get("annotation") or {}
        ann.update(a.get("annotators") or []); adj = adj or bool(a.get("adjudicated"))
        split[d.get("split")] = split.get(d.get("split"), 0) + 1
    return dict(annotators=sorted(ann), any_adjudicated=adj, splits=split)


def ans_json(rec, units: dict) -> dict:
    return dict(qid=rec.qid, query=rec.query, key=rec.key, state=rec.state, value=rec.value,
                unit=units.get(rec.key, ""), reason=rec.reason, validity=rec.validity, claims=list(rec.claims),
                citations=[dict(chunk_id=c.chunk_id, version_id=c.version_id, span=c.span) for c in rec.citations],
                trace=list(rec.trace), version_id=rec.version_id,
                history=[dict(h) for h in rec.history][-4:])


def same(state, value, gstate, gvalue) -> bool:
    if gstate == "abstain":
        return state == "abstain"
    return state == "value" and value is not None and gvalue is not None and abs(float(value) - float(gvalue)) < 1e-6


def line_diff(a: str, b: str):
    """Line-level diff for display -> (v1 lines, v2 lines) each [{t, tag}] with tag in same|del|add|chg."""
    al, bl = a.splitlines(), b.splitlines()
    sm = difflib.SequenceMatcher(a=al, b=bl, autojunk=False)
    L, R = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            L += [dict(t=x, tag="same") for x in al[i1:i2]]; R += [dict(t=x, tag="same") for x in bl[j1:j2]]
        elif op == "delete":
            L += [dict(t=x, tag="del") for x in al[i1:i2]]
        elif op == "insert":
            R += [dict(t=x, tag="add") for x in bl[j1:j2]]
        else:
            L += [dict(t=x, tag="chg") for x in al[i1:i2]]; R += [dict(t=x, tag="chg") for x in bl[j1:j2]]
    return L, R


def graph_json(ctx: Context, qkeys: dict) -> dict:
    og, ng, gd = ctx.old_graph, ctx.new_graph, ctx.gdiff
    changed = set(gd.changed_keys) | set(gd.rule_changed)
    # descendants of changed keys in either graph = nodes whose value can move
    desc, st = set(), list(changed)
    while st:
        x = st.pop()
        for g in (og, ng):
            for c in g.children.get(x, ()):
                if c not in desc:
                    desc.add(c); st.append(c)
    nodes = {}
    for k in sorted(og.nodes | ng.nodes):
        depth = ng.depth(k) if k in ng.nodes else og.depth(k)
        vals_old = sorted({f.value for f in ctx.old_ext.facts if f.key == k})
        vals_new = sorted({f.value for f in ctx.new_ext.facts if f.key == k})
        e, r = (k.split("|", 1) + [""])[:2]
        nodes[k] = dict(id=k, entity=e, relation=r, depth=depth, changed=k in changed, downstream=k in desc,
                        old_values=vals_old, new_values=vals_new, derived=bool(og.parents.get(k) or ng.parents.get(k)),
                        queries=qkeys.get(k, []))
    edges = []
    for (s, t) in sorted(set(og.edges) | set(ng.edges)):
        eo, en = og.edges.get((s, t)), ng.edges.get((s, t))
        edges.append(dict(s=s, t=t, old=eo.status if eo else None, new=en.status if en else None,
                          kind=(en or eo).kind))
    return dict(nodes=list(nodes.values()), edges=edges)


def metrics_for(engine, old_recs, v1, v2, rep, gold_ok_allowed, gold):
    ctx = engine.last_ctx
    n = len(old_recs)
    # FullRefresh reference on the SAME inputs/config (recompute everything)
    full = {}
    tokens_full = None
    try:
        ns = types.SimpleNamespace(documents={"v1": v1, "v2": v2}, queries=[dict(qid=q, text=r.query) for q, r in old_recs.items()])
        c2 = Context(ns, engine.cfg, engine.llm)
        for q, r in old_recs.items():
            o = copy.deepcopy(r); o.version_id = "v1"
            full[q] = c2.recompute(o)
        tokens_full = c2.cost.total_tokens
    except Exception:
        full = {}
    cm = ctx.cost if ctx else None
    m = dict(n=n, tokens_engine=cm.total_tokens if cm else None, tokens_full=tokens_full,
             recomputed=rep.counts.get("recompute", 0) + rep.counts.get("revalidate_recomputed", 0),
             revalidated=rep.counts.get("revalidate_retained", 0), retained=rep.counts.get("retain", 0),
             needs_review=rep.counts.get("status:needs_review", 0), valid=rep.counts.get("status:valid", 0),
             unverified=rep.counts.get("status:unverified", 0))
    return m, full


# ------------------------------------------------------------------------------------------------ session building
_LLM = None
_LLM_ERR = None


def get_llm():
    """Optional live model. Off by default (offline deterministic pipeline). Enable with env vars:
    REVAWARE_LLM=groq|gemini|openrouter|anthropic  [REVAWARE_LLM_MODEL=...]  plus the provider key (e.g. GROQ_API_KEY).
    One preflight call; if it fails the demo keeps running offline and the UI says why."""
    global _LLM, _LLM_ERR
    prov = os.environ.get("REVAWARE_LLM", "").strip().lower()
    if not prov or _LLM is not None or _LLM_ERR is not None:
        return _LLM
    try:
        from revaware.generation.llm_runtime import InstrumentedClient
        from revaware.generation.openai_compat import make_live_client, ping
        inner = make_live_client(prov, os.environ.get("REVAWARE_LLM_MODEL") or None)
        ping(inner)
        _llm_dir = os.environ.get("REVAWARE_LLM_DIR") or os.path.join(os.path.dirname(os.path.abspath(os.environ.get("REVAWARE_DB", os.path.join(ROOT, "outputs", "state", "sessions.sqlite3")))), "llm")
        os.makedirs(_llm_dir, exist_ok=True)
        _LLM = InstrumentedClient(inner, cache_dir=os.path.join(_llm_dir, "cache"),
                                  log_path=os.path.join(_llm_dir, "calls.jsonl"),
                                  max_retries=3, backoff_base=2.0, backoff_cap=20.0)
    except Exception as e:
        _LLM_ERR = f"{type(e).__name__}: {e}"
    return _LLM


def new_engine(offline: bool = False) -> UpdateEngine:
    return UpdateEngine(llm=None if offline else get_llm())    # in-memory; default robust config + uncertainty policy


@app.get("/api/mode")
def mode():
    llm = get_llm()
    return jsonify(mode="llm" if llm else "offline", model=getattr(llm, "model", None) if llm else None, error=_LLM_ERR)


def make_session(docs1: dict, docs2: dict, questions: "OrderedDict[str, str]", meta: dict, gold: dict | None, v2_is_original: bool):
    eng = new_engine()
    recs = eng.bootstrap("v1", docs1, dict(questions))
    sid = uuid.uuid4().hex[:10]
    s = dict(sid=sid, engine=eng, docs1=docs1, docs2=docs2, questions=OrderedDict(questions), meta=meta, gold=gold,
             v2_is_original=v2_is_original, revised=False, extra=0, result=None, units=unit_map(eng, docs1, docs2))
    with _lock:
        _sessions[sid] = s
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
    _persist(s)
    return s, recs


def _persist(s):
    """Durable replay recipe (SQLite WAL): inputs + revised flag + result. The engine is rebuilt deterministically on a miss."""
    try:
        _STORE.put_session(s["sid"], dict(docs1=s["docs1"], docs2=s["docs2"], questions=list(s["questions"].items()), meta=s["meta"], gold=s["gold"], v2_is_original=s["v2_is_original"],
                                          revised=s["revised"], extra=s["extra"], result=s["result"], new_docs=s.get("new_docs")))
    except Exception as e:                       # persistence must never break the demo
        _log.warning(json.dumps(dict(event="persist_failed", sid=s["sid"], error=str(e))))


def _restore(sid):
    d = _STORE.get_session(sid)
    if not d: return None
    eng = new_engine(); qs = OrderedDict(d["questions"]); base = OrderedDict((k, v) for k, v in qs.items() if not k.startswith("u"))
    eng.bootstrap("v1", d["docs1"], dict(base))
    if len(qs) > len(base): eng.add_questions({k: v for k, v in qs.items() if k.startswith("u")})
    s = dict(sid=sid, engine=eng, docs1=d["docs1"], docs2=d["docs2"], questions=qs, meta=d["meta"], gold=d["gold"], v2_is_original=d["v2_is_original"], revised=False,
             extra=d["extra"], result=d["result"], units=unit_map(eng, d["docs1"], d["docs2"]))
    if d["revised"]:
        eng.process_revision("v2", d.get("new_docs") or d["docs2"]); s["revised"] = True
    with _lock: _sessions[sid] = s
    return s


def state_json(s, recs=None) -> dict:
    eng = s["engine"]
    recs = recs if recs is not None else list(eng.records.values())
    ext = dict(v1=extraction_json(eng, s["docs1"]), v2=extraction_json(eng, s["docs2"]))
    return dict(sid=s["sid"], meta=s["meta"], revised=s["revised"], extraction=ext,
                docs={k: dict(v1=s["docs1"].get(k, ""), v2=s["docs2"].get(k, "")) for k in sorted(set(s["docs1"]) | set(s["docs2"]))},
                answers=[ans_json(r, s["units"]) for r in recs], has_gold=bool(s["gold"]) and s["v2_is_original"],
                result=s["result"])


def get_session(sid: str) -> dict:
    s = _sessions.get(sid) or _restore(sid)
    if not s:
        raise KeyError("session expired or unknown - reload the scenario")
    return s


# ------------------------------------------------------------------------------------------------ routes
@app.get("/")
def landing():
    """Public project page; its 'Try now' button leads to /login, then to the application at /app."""
    return send_from_directory(app.static_folder, "landing.html")


@app.get("/app")
def app_home():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/scenarios")
def scenarios():
    out = []
    for name, (label, _) in SETS.items():
        raw = _load_set(name)
        items = [dict(id=d["scenario_id"], domain=d.get("domain"), types=d.get("revision_types", []), n_queries=len(d["queries"]),
                      n_docs=len(d["documents"]["v1"])) for d in raw]
        if items:
            out.append(dict(set=name, label=label, scenarios=items, provenance=provenance(raw)))
    return jsonify(out)


@app.post("/api/session")
def create_session():
    body = request.get_json(force=True, silent=True) or {}
    try:
        if body.get("custom"):
            c = body["custom"]
            v1, v2 = (c.get("v1") or "").strip(), (c.get("v2") or "").strip()
            qs = [q.strip() for q in (c.get("questions") or []) if q.strip()]
            if not v1 or not qs:
                return jsonify(error="Custom mode needs document v1 and at least one question."), 400
            docs1, docs2 = {"document": v1}, {"document": v2 or v1}
            questions = OrderedDict((f"q{i+1}", t) for i, t in enumerate(qs))
            meta = dict(id="custom", set="custom", domain="custom", types=[], note="Free text. Gold labels do not exist for custom input.")
            s, recs = make_session(docs1, docs2, questions, meta, None, False)
            return jsonify(state_json(s, recs))
        d = _find(body.get("set", "natural"), body.get("scenario_id", ""))
        docs1 = dict(d["documents"]["v1"]); docs2 = dict(d["documents"]["v2"])
        questions = OrderedDict((q["qid"], q["text"]) for q in d["queries"])
        gold = {q["qid"]: dict(state=q["new"]["state"], value=q["new"].get("value"), reason=q["new"].get("reason"),
                               impact=q["gold_impact"], category=q.get("category"), depth=q.get("depth")) for q in d["queries"]}
        meta = dict(id=d["scenario_id"], set=body.get("set"), domain=d.get("domain"), types=d.get("revision_types", []),
                    annotation=d.get("annotation"), split=d.get("split"))
        s, recs = make_session(docs1, docs2, questions, meta, gold, True)
        return jsonify(state_json(s, recs))
    except KeyError as e:
        return jsonify(error=str(e)), 404
    except InvalidRevision as e:
        return jsonify(error=str(e)), 400


@app.post("/api/session/<sid>/ask")
def ask(sid):
    body = request.get_json(force=True, silent=True) or {}
    text = (body.get("text") or "").strip()
    if not text:
        return jsonify(error="Type a question."), 400
    if len(text) > 400:
        return jsonify(error="Question too long (max 400 chars)."), 400
    try:
        with _lock:
            s = get_session(sid)
            if s["revised"]:
                return jsonify(error="Questions can only be added before the revision is applied (versions are immutable)."), 409
            s["extra"] += 1
            qid = f"u{s['extra']}"
            s["engine"].add_questions({qid: text})
            s["questions"][qid] = text
            return jsonify(answer=ans_json(s["engine"].records[qid], s["units"]))
    except KeyError as e:
        return jsonify(error=str(e)), 404
    except InvalidRevision as e:
        return jsonify(error=str(e)), 400


@app.post("/api/session/<sid>/revise")
def revise(sid):
    body = request.get_json(force=True, silent=True) or {}
    try:
        with _lock:
            s = get_session(sid)
            eng = s["engine"]
            if s["revised"]:
                return jsonify(error="Revision already applied. Use Replay to run again."), 409
            new_docs = body.get("v2") or s["docs2"]
            if not isinstance(new_docs, dict):
                return jsonify(error="v2 must be an object {doc_name: text}."), 400
            orig = s["docs2"]
            edited = any(new_docs.get(k) != orig.get(k) for k in set(new_docs) | set(orig))
            problems = validate_documents(new_docs)
            if problems:                                    # reject BEFORE touching session state so a retry still works
                return jsonify(error=f"Revision rejected by input validation: {problems}. Engine state untouched."), 400
            s["docs2"] = dict(new_docs)
            old_recs = {q: copy.deepcopy(r) for q, r in eng.records.items()}
            rep = eng.process_revision("v2", new_docs)
            if rep.status in ("no_change", "rejected"):
                s["docs2"] = orig
                return jsonify(error=f"Revision {rep.status}: {'; '.join(rep.errors)}"), 400
            s["revised"] = True
            s["v2_is_original"] = s["v2_is_original"] and not edited
            s["units"] = unit_map(eng, s["docs1"], new_docs)
            gold = s["gold"] if (s["gold"] and s["v2_is_original"]) else None
            m, full = metrics_for(eng, old_recs, s["docs1"], new_docs, rep, True, gold)
            audits = {a.qid: a for a in rep.audit}
            rows = []
            ok_no = ok_us = ok_full = ok_us_value = n_gold = 0
            for qid, old in old_recs.items():
                new = eng.records[qid]; a = audits.get(qid)
                g = gold.get(qid) if gold else None
                row = dict(qid=qid, query=old.query, key=old.key,
                           impact=a.impact if a else "", action_planned=a.action_planned if a else "", action_taken=a.action_taken if a else "",
                           reasons=a.reasons if a else [], signals=a.uncertainty_signals if a else {},
                           final_status=a.final_status if a else new.validity, validation=a.validation if a else {},
                           dependency_paths=a.dependency_paths if a else [], detected_changes=a.detected_changes if a else {},
                           attempts=a.attempts if a else 1, error=a.error if a else None,
                           old=ans_json(old, s["units"]), new=ans_json(new, s["units"]))
                f = full.get(qid)
                if f is not None:
                    row["full_refresh"] = dict(state=f.state, value=f.value, unit=s["units"].get(f.key, ""))
                if g:
                    n_gold += 1
                    row["gold"] = dict(state=g["state"], value=g["value"], reason=g["reason"], impact=g["impact"], unit=s["units"].get(old.key, ""))
                    row["ok_no_update"] = same(old.state, old.value, g["state"], g["value"])
                    row["ok_engine"] = same(new.state, new.value, g["state"], g["value"])
                    row["ok_full"] = None if f is None else same(f.state, f.value, g["state"], g["value"])
                    ok_no += row["ok_no_update"]; ok_us += row["ok_engine"]; ok_full += bool(row["ok_full"])
                rows.append(row)
            if gold:
                m.update(n_gold=n_gold, correct_no_update=ok_no, correct_engine=ok_us, correct_full=ok_full)
            qkeys = {}
            for r in eng.records.values():
                qkeys.setdefault(r.key, []).append(r.qid)
            diffs = {}
            ext_res = dict(v1=extraction_json(eng, s["docs1"]), v2=extraction_json(eng, new_docs))
            for k in sorted(set(s["docs1"]) | set(new_docs)):
                L, R = line_diff(s["docs1"].get(k, ""), new_docs.get(k, ""))
                diffs[k] = dict(v1=L, v2=R)
            res = dict(status=rep.status, errors=rep.errors, counts=rep.counts, rows=rows, metrics=m, diff=diffs,
                       graph=graph_json(eng.last_ctx, qkeys) if eng.last_ctx else None,
                       extraction=ext_res, gold_applicable=bool(gold), edited=edited, chunk_summary=eng.last_ctx.diff.summary() if eng.last_ctx else None,
                       review=eng.review_queue())
            s["result"] = res; s["revised"] = True; s["new_docs"] = new_docs; _persist(s)
            try: _STORE.append_audit(sid, [a if isinstance(a, dict) else getattr(a, "to_dict", lambda: {})() for a in (eng.audit if isinstance(eng.audit, list) else eng.audit.values() if isinstance(eng.audit, dict) else [])])
            except Exception as e: _log.warning(json.dumps(dict(event="audit_persist_failed", sid=sid, error=str(e))))
            return jsonify(res)
    except KeyError as e:
        return jsonify(error=str(e)), 404


@app.post("/api/session/<sid>/resolve")
def resolve(sid):
    body = request.get_json(force=True, silent=True) or {}
    try:
        with _lock:
            s = get_session(sid)
            val = body.get("value")
            rec = s["engine"].resolve_review(body.get("qid", ""), bool(body.get("accept", True)),
                                            None if val in (None, "") else float(val), str(body.get("note", ""))[:300])
            s["result"]["review"] = s["engine"].review_queue()
            for r in s["result"]["rows"]:
                if r["qid"] == rec.qid:
                    r["final_status"] = rec.validity; r["new"] = ans_json(rec, s["units"])
            return jsonify(answer=ans_json(rec, s["units"]), review=s["result"]["review"], status=s["engine"].status_summary())
    except KeyError as e:
        return jsonify(error=str(e)), 404
    except ValueError:
        return jsonify(error="Override value must be a number."), 400


@app.get("/api/session/<sid>/audit")
def audit(sid):
    try:
        return jsonify(get_session(sid)["engine"].audit)
    except KeyError as e:
        return jsonify(error=str(e)), 404


@app.get("/api/claims")
def claims():
    import hashlib
    p = next((q for q in (os.path.join(ROOT, "CLAIMS.md"), os.path.join(ROOT, "paper", "CLAIMS.md")) if os.path.exists(q)), None)
    t = open(p).read() if p else ""
    return jsonify(text=t, sha256=hashlib.sha256(t.encode()).hexdigest()[:12], modified=os.path.getmtime(p) if p else None)


@app.get("/api/evalset")
def evalset():
    name = request.args.get("set", "natural")
    if name not in SETS:
        return jsonify(error="unknown set"), 404
    if name in _evalcache:
        return jsonify(_evalcache[name])
    rows, tot = [], dict(n=0, no=0, us=0, full=0, rec=0, tok_us=0, tok_full=0, review=0)
    scs = _load_set(name)[:EVALSET_LIMIT]
    for d in scs:
        try:
            eng = new_engine(offline=True)          # whole-set runs are always the deterministic pipeline (fast, no API calls)
            qs = {q["qid"]: q["text"] for q in d["queries"]}
            eng.bootstrap("v1", d["documents"]["v1"], qs)
            old = {q: copy.deepcopy(r) for q, r in eng.records.items()}
            rep = eng.process_revision("v2", d["documents"]["v2"])
            if rep.status not in ("applied", "partial"):
                continue
            m, full = metrics_for(eng, old, d["documents"]["v1"], d["documents"]["v2"], rep, True, None)
            no = us = fr = 0
            for q in d["queries"]:
                g = q["new"]
                no += same(old[q["qid"]].state, old[q["qid"]].value, g["state"], g.get("value"))
                r = eng.records[q["qid"]]; us += same(r.state, r.value, g["state"], g.get("value"))
                f = full.get(q["qid"]); fr += bool(f is not None and same(f.state, f.value, g["state"], g.get("value")))
            n = len(d["queries"])
            rows.append(dict(id=d["scenario_id"], domain=d.get("domain"), types=d.get("revision_types", []), n=n, no_update=no, engine=us, full=fr,
                             recomputed=m["recomputed"], revalidated=m["revalidated"], retained=m["retained"], needs_review=m["needs_review"],
                             tok_engine=m["tokens_engine"], tok_full=m["tokens_full"]))
            tot["n"] += n; tot["no"] += no; tot["us"] += us; tot["full"] += fr; tot["rec"] += m["recomputed"]
            tot["tok_us"] += m["tokens_engine"] or 0; tot["tok_full"] += m["tokens_full"] or 0; tot["review"] += m["needs_review"]
        except Exception as e:                                  # one bad scenario must not blank the table
            rows.append(dict(id=d.get("scenario_id", "?"), error=f"{type(e).__name__}: {e}"))
    out = dict(set=name, label=SETS[name][0], rows=rows, totals=tot, capped=len(_load_set(name)) > EVALSET_LIMIT, provenance=provenance(scs))
    _evalcache[name] = out
    return jsonify(out)


# ---- Phase 6: simple authentication + structured access log
def _keys() -> list: return [k for k in os.environ.get("REVAWARE_API_KEYS", "").split(",") if k.strip()]


PAGES = {"/app", "/genai", "/static/index.html", "/static/genai.html"}


@app.before_request
def _auth_and_time():
    request._t0 = _time.perf_counter()
    if not auth.auth_required(): return None
    p = request.path
    if p == "/api/health": return None
    page = p in PAGES
    if not (page or p.startswith("/api/")): return None                     # landing page, login page, static assets and /auth/* stay public
    if not auth.is_authenticated():
        if page: return redirect("/login?next=" + ("/genai" if "genai" in p else "/app"))
        return jsonify(error="authentication required (sign in at /login, or send X-API-Key / Authorization: Bearer)"), 401
    if request.method not in ("GET", "HEAD", "OPTIONS") and auth.cookie_authenticated():   # CSRF: cookie-authenticated writes must come from this site
        origin = request.headers.get("Origin")
        if origin and urlparse(origin).netloc != request.host: return jsonify(error="cross-site request refused"), 403
    return None


@app.get("/api/health")
def health():
    return jsonify(ok=True, sessions_in_memory=len(_sessions), sessions_persisted=_STORE.count_sessions(), journal_mode=_STORE.journal_mode(), auth_enabled=bool(_keys()))


@app.after_request
def _access_log(resp):
    try:
        sid = (request.view_args or {}).get("sid")
        _log.info(json.dumps(dict(event="request", method=request.method, path=request.path, status=resp.status_code, sid=sid,
                                  ms=round((_time.perf_counter() - getattr(request, "_t0", _time.perf_counter())) * 1000, 1), auth=bool(_keys()))))
    except Exception: pass
    return resp


@app.after_request
def no_cache(resp):
    """Always serve the current UI (a stale cached page once showed outdated wording)."""
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.errorhandler(Exception)
def on_error(e):
    code = getattr(e, "code", 500)
    return jsonify(error=f"{type(e).__name__}: {e}"), code if isinstance(code, int) else 500


import genai_routes                                                  # noqa: E402  (GenAI-mode page and API)
genai_routes.register(app, get_llm, ROOT, lambda: _LLM_ERR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    print(f"RevAware demo -> http://{a.host}:{a.port}")
    app.run(host=a.host, port=a.port, threaded=True, debug=False)
