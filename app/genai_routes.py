"""GenAI-mode API: /genai page + /api/genai/*.  Needs a live model (REVAWARE_LLM + key); otherwise answers 503 with the reason."""
from __future__ import annotations
import glob, json, os, uuid
from collections import OrderedDict

from flask import jsonify, request, send_from_directory

from revaware.genai import Maintainer


def register(app, get_llm, root, llm_error=lambda: None):
    sessions: "OrderedDict[str, dict]" = OrderedDict()
    default_calib = os.path.join(root, "data", "calibration", "genai_tau.json")
    calib_of = lambda: app.config.get("GENAI_CALIB") or default_calib          # overridable (tests)
    dirs = [os.path.join(root, "data", "bench", d) for d in ("revimpact_v0.1", "mined_candidates_redis")]

    def presets():
        out = []
        for d in dirs:
            for f in sorted(glob.glob(os.path.join(d, "*.json"))):
                if f.endswith("manifest.json"): continue
                it = json.load(open(f)); out.append(dict(id=f"{os.path.basename(d)}/{it['scenario_id']}", label=f"{it['scenario_id']} ({it['provenance']['origin']}, {len(it['questions'])}q)"))
        return out

    def load(pid):
        d, sid = pid.split("/", 1)
        if d not in ("revimpact_v0.1", "mined_candidates_redis") or "/" in sid or ".." in sid: raise KeyError("unknown preset")
        return json.load(open(os.path.join(root, "data", "bench", d, f"{sid}.json")))

    def need_llm():
        llm = get_llm()
        if llm is None:
            return None, (jsonify(error="GenAI mode needs a live model. Start the server with GROQ_API_KEY and REVAWARE_LLM=groq. " + str(llm_error() or "")), 503)
        return llm, None

    @app.get("/genai")
    def genai_page():
        return send_from_directory(app.static_folder, "genai.html")

    @app.get("/api/genai/status")
    def genai_status():
        llm = get_llm(); calib = calib_of(); c = json.load(open(calib)) if os.path.exists(calib) else None
        return jsonify(llm=bool(llm), model=getattr(llm, "model", None) if llm else None, error=llm_error(), calibration=c)

    @app.get("/api/genai/presets")
    def genai_presets():
        return jsonify(presets())

    @app.post("/api/genai/session")
    def genai_session():
        llm, err = need_llm()
        if err: return err
        b = request.get_json(force=True, silent=True) or {}
        try:
            if b.get("custom"):
                c = b["custom"]; d1, d2 = {"document": (c.get("v1") or "").strip()}, {"document": (c.get("v2") or c.get("v1") or "").strip()}
                qs = [q.strip() for q in c.get("questions") or [] if q.strip()]
                gold, meta = {}, dict(id="custom", origin="custom")
            else:
                it = load(b.get("preset", "")); d1, d2 = dict(it["documents"]["v1"]), dict(it["documents"]["v2"])
                qs = [q["text"] for q in it["questions"]]
                gold = {f"q{i + 1}": dict(label=q["impact_label"], source=q["label_source"]) for i, q in enumerate(it["questions"]) if q["impact_label"]}
                meta = dict(id=it["scenario_id"], origin=it["provenance"]["origin"], annotators=it["provenance"].get("annotators"))
        except (KeyError, FileNotFoundError):
            return jsonify(error="unknown preset"), 404
        if not d1["document" if b.get("custom") else next(iter(d1))] or not qs: return jsonify(error="Need a document and at least one question."), 400
        if any(len(t) > 8000 for t in list(d1.values()) + list(d2.values())) or len(qs) > 8 or any(len(q) > 300 for q in qs):
            return jsonify(error="Limits: documents <= 8000 chars, <= 8 questions, questions <= 300 chars."), 400
        m = Maintainer(llm, calib_path=calib_of()); ans = m.bootstrap(d1, {f"q{i + 1}": q for i, q in enumerate(qs)})
        sid = uuid.uuid4().hex[:10]; sessions[sid] = dict(m=m, d1=d1, d2=d2, gold=gold, revised=False, orig_v2=dict(d2))
        while len(sessions) > 30: sessions.popitem(last=False)
        return jsonify(sid=sid, meta=meta, docs=dict(v1=d1, v2=d2), answers=[a.__dict__ for a in ans], tau=m.tau, calibrated=bool(m.calibration),
                       llm_calls=m.calls, tokens=m.tokens, failures=dict(m.fail))

    @app.post("/api/genai/session/<sid>/revise")
    def genai_revise(sid):
        s = sessions.get(sid)
        if not s: return jsonify(error="session expired - load again"), 404
        if s["revised"]: return jsonify(error="already revised - load again"), 409
        v2 = (request.get_json(force=True, silent=True) or {}).get("v2") or s["d2"]
        if not isinstance(v2, dict) or not all(isinstance(t, str) and t.strip() and len(t) <= 8000 for t in v2.values()) or set(v2) != set(s["d1"]):
            return jsonify(error="v2 must contain the same document names, non-empty, <= 8000 chars."), 400
        rep = s["m"].revise(v2); s["revised"] = True
        edited = v2 != s["orig_v2"]
        for r in rep["rows"]:
            g = None if edited else s["gold"].get(r["qid"])
            if g:
                r["gold"] = g; r["gold_check"] = ("missed_stale" if g["label"] != "unaffected" and r["action"] == "retain" else "ok")
        rep["gold_applicable"] = bool(s["gold"]) and not edited
        return jsonify(rep)
