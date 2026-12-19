"""Latent-world scenario generator.

Gold labels are computed from a latent world model with code that is *independent* of
the extractors/readers under test (see `gold_eval`). Text is rendered with template
variants, paraphrases the regex extractor cannot parse, and distractor paragraphs.

IMPORTANT: this yields *synthetic-by-construction* gold. It is a development / pilot
resource. A publishable benchmark still needs human-written natural documents,
double annotation and adjudication (docs/ANNOTATION_GUIDE.md).
"""
from __future__ import annotations
import copy, random
from typing import Dict, List, Tuple
from ..extraction.lexicon import RELATIONS
from ..revisions.revision_types import ALL_TYPES

TECH = dict(
    name="tech",
    leaves=["Billing", "Search", "Catalog", "Payments", "Inventory", "Gateway", "Orders", "Auth",
            "Shipping", "Analytics", "Messaging", "Reporting"],
    leaf_suffix=" Service",
    layers=[["East Cluster", "West Cluster", "North Cluster", "South Cluster"],
            ["Eastern Region", "Western Region"], ["Global Platform"]],
    leaf_rels=["capacity", "timeout", "memory", "cost"],
    agg_rels=["capacity", "memory", "cost"],
    min_ok=["capacity"], scope="the EU region",
    ranges={"capacity": (50, 500, 10), "timeout": (5, 60, 1), "memory": (256, 4096, 64), "cost": (100, 2000, 50)})
POLICY = dict(
    name="policy",
    leaves=["Basic", "Plus", "Premier", "Student", "Senior", "Starter", "Family", "Corporate"],
    leaf_suffix=" Plan",
    layers=[["Household Bundle", "Group Bundle", "Workplace Bundle", "Campus Bundle"],
            ["Eastern Programme", "Western Programme"], ["National Scheme"]],
    leaf_rels=["waiting period", "claim limit", "deductible"],
    agg_rels=["claim limit", "deductible"],
    min_ok=["claim limit"], scope="the northern district",
    ranges={"waiting period": (7, 90, 1), "claim limit": (1000, 50000, 500), "deductible": (50, 1000, 50)})
DOMAINS = {"tech": TECH, "policy": POLICY}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def _fmt(v) -> str:
    return str(int(v)) if float(v) == int(v) else str(v)


def _lst(xs: List[str]) -> str:
    return xs[0] if len(xs) == 1 else (", ".join(xs[:-1]) + " and " + xs[-1])


# ----------------------------------------------------------------- world
def build_world(rng: random.Random, dom: dict, depth: int, n_leaf: int, p_para: float = 0.12, p_rule_para: float = 0.2) -> dict:
    depth = {3: 3 if n_leaf >= 8 else 2, 2: 2 if n_leaf >= 4 else 1, 1: 1}[depth]
    leaves = [x + dom["leaf_suffix"] for x in rng.sample(dom["leaves"], n_leaf)]
    sizes = {1: [1], 2: [2, 1], 3: [4, 2, 1]}[depth]
    if depth == 2 and n_leaf >= 6 and rng.random() < 0.5:
        sizes = [3, 1]
    w = {"domain": dom["name"], "leaf_order": list(leaves), "agg_order": [], "facts": {}, "rules": {}, "notes": [], "ops": []}
    cur = leaves
    for li, size in enumerate(sizes):
        pool = dom["layers"][{1: [2], 2: [0, 2], 3: [0, 1, 2]}[depth][li]]
        names = rng.sample(pool, size) if size > 1 else [pool[0]]
        bounds = [round(i * len(cur) / size) for i in range(size + 1)]
        for name, a, b in zip(names, bounds[:-1], bounds[1:]):
            grp = cur[a:b]
            w["agg_order"].append(name)
            for rel in dom["agg_rels"]:
                op = "min" if (rel in dom["min_ok"] and rng.random() < 0.35) else "sum"
                w["rules"][f"{name}|{rel}"] = {"op": op, "operands": list(grp), "para": rng.random() < p_rule_para, "style": 0}
        cur = names
    for e in leaves:
        for rel in dom["leaf_rels"]:
            lo, hi, st = dom["ranges"][rel]
            v = rng.randrange(lo, hi + 1, st)
            w["facts"][f"{e}|{rel}"] = {"v": v, "style": rng.randint(0, 1), "para": rng.random() < p_para,
                                        "scope": None, "deleted": False}
        if rng.random() < 0.6:
            w["ops"].append({"entity": e, "day": rng.choice(DAYS)})
    w["top"] = w["agg_order"][-1]
    return w


# ------------------------------------------------------------- rendering
def render_fact(f: dict, key: str, dom: dict) -> str:
    e, r = key.split("|", 1)
    spec = RELATIONS[r]
    forms = spec["render_para"] if f["para"] else spec["render"]
    s = forms[f["style"] % len(forms)].replace("{E}", e).replace("{V}", _fmt(f["v"]))
    if f.get("scope"):
        s += f", but only in {f['scope']}"
    return s + "."


def render_rule(rule: dict, key: str) -> str:
    t, r = key.split("|", 1)
    lst = _lst(rule["operands"])
    if rule["op"] == "sum":
        return (f"{lst} together provide the combined {r} of {t}." if rule["para"]
                else f"The total {r} of {t} is the sum of the {r} of {lst}.")
    return (f"{t} is limited by the lowest {r} among {lst}." if rule["para"]
            else f"The effective {r} of {t} is the minimum of the {r} of {lst}.")


def render_note(n: dict) -> str:
    e, r = n["key"].split("|", 1)
    u = RELATIONS[r]["unit"]
    if n["supersedes"]:
        return f"Update: The {r} of {e} is now {_fmt(n['v'])} {u}. This supersedes the earlier figure of {_fmt(n['old'])}."
    return f"Note: The {r} of {e} is {_fmt(n['v'])} {u}."


def render(w: dict, dom: dict) -> Tuple[Dict[str, str], Dict[str, Tuple[str, str]]]:
    """-> (docs, locator) where locator maps 'fact:key'/'rule:key'/'note:i' to (chunk_id, sentence)."""
    loc, docs = {}, {}
    paras = []
    for e in w["leaf_order"]:
        sents = []
        for rel in dom["leaf_rels"]:
            k = f"{e}|{rel}"
            f = w["facts"].get(k)
            if f and not f["deleted"]:
                s = render_fact(f, k, dom); sents.append(s); loc[f"fact:{k}"] = (f"services#{len(paras)}", s.rstrip("."))
        paras.append(f"## {e}\n" + " ".join(sents))
    docs["services"] = "\n\n".join(paras)
    paras = []
    for t in w["agg_order"]:
        sents = []
        for rel in dom["agg_rels"]:
            k = f"{t}|{rel}"
            s = render_rule(w["rules"][k], k); sents.append(s); loc[f"rule:{k}"] = (f"architecture#{len(paras)}", s.rstrip("."))
        paras.append(f"## {t}\n" + " ".join(sents))
    docs["architecture"] = "\n\n".join(paras)
    docs["operations"] = "\n\n".join(f"## {o['entity']} operations\nThe on-call rotation for {o['entity']} changes on {o['day']}s."
                                     for o in w["ops"]) or "## Operations\nNo on-call changes are planned."
    if w["notes"]:
        ps = []
        for i, n in enumerate(w["notes"]):
            s = render_note(n); loc[f"note:{i}"] = (f"release_notes#{i}", s.split(". This")[0].rstrip("."))
            ps.append(f"## Release note {i + 1}\n{s}")
        docs["release_notes"] = "\n\n".join(ps)
    return docs, loc


# ------------------------------------------------------------------ gold
def statements(w: dict) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for k, f in w["facts"].items():
        if not f["deleted"]:
            out.setdefault(k, []).append({"v": f["v"], "scope": f.get("scope"), "supersedes": False})
    for n in w["notes"]:
        out.setdefault(n["key"], []).append({"v": n["v"], "scope": None, "supersedes": n["supersedes"]})
    return out


def gold_eval(w: dict, entity: str, relation: str, _stack=()) -> dict:
    key = f"{entity}|{relation}"
    if key in w["rules"]:
        rule, vals = w["rules"][key], []
        for o in rule["operands"]:
            sub = gold_eval(w, o, relation, _stack + (key,))
            if sub["state"] != "value":
                return {"state": "abstain", "value": None, "reason": f"dependency:{o}:{sub['reason']}"}
            vals.append(sub["value"])
        return {"state": "value", "value": float(sum(vals) if rule["op"] == "sum" else min(vals)), "reason": "derived"}
    st = statements(w).get(key, [])
    if not st: return {"state": "abstain", "value": None, "reason": "insufficient_evidence"}
    if any(s["scope"] for s in st): return {"state": "abstain", "value": None, "reason": "scope"}
    vals = {s["v"] for s in st}
    if len(vals) == 1: return {"state": "value", "value": float(next(iter(vals))), "reason": "direct"}
    sup = [s for s in st if s["supersedes"]]
    if sup: return {"state": "value", "value": float(sup[-1]["v"]), "reason": "direct_superseded"}
    return {"state": "abstain", "value": None, "reason": "conflict"}


def gold_ancestors(w: dict, key: str) -> set:
    out = set()
    if key in w["rules"]:
        r = key.split("|", 1)[1]
        for o in w["rules"][key]["operands"]:
            k2 = f"{o}|{r}"; out |= {k2} | gold_ancestors(w, k2)
    return out


def height(w: dict, key: str) -> int:
    if key not in w["rules"]: return 0
    r = key.split("|", 1)[1]
    return 1 + max(height(w, f"{o}|{r}") for o in w["rules"][key]["operands"])


def _sig_table(w: dict) -> dict:
    t = {k: sorted((s["v"], s["scope"] or "", s["supersedes"]) for s in v) for k, v in statements(w).items()}
    t.update({f"rule:{k}": (r["op"], tuple(sorted(r["operands"]))) for k, r in w["rules"].items()})
    return t


# -------------------------------------------------------------- revisions
def _pick_fact(rng, w, dom, agg_only=True, avoid=()):
    rels = dom["agg_rels"] if agg_only else dom["leaf_rels"]
    ks = [k for k, f in w["facts"].items() if not f["deleted"] and k.split("|")[1] in rels and k not in avoid]
    return rng.choice(sorted(ks)) if ks else None


def _new_value(rng, dom, key, old):
    lo, hi, st = dom["ranges"][key.split("|")[1]]
    for _ in range(20):
        v = rng.randrange(lo, hi + 1, st)
        if v != old: return v
    return old + st


def apply_revision(rng: random.Random, w: dict, dom: dict, rtype: str) -> Tuple[dict, str]:
    w2 = copy.deepcopy(w)
    depth = max(height(w, w["top"]), 1)
    if rtype == "multi_hop" and depth < 2: rtype = "value_change"
    if rtype == "value_change" or rtype == "multi_hop":
        for _ in range(rng.choice([1, 2]) if rtype == "value_change" else 1):
            k = _pick_fact(rng, w2, dom)
            w2["facts"][k]["v"] = _new_value(rng, dom, k, w2["facts"][k]["v"])
    elif rtype == "addition":
        pool = [x + dom["leaf_suffix"] for x in dom["leaves"] if x + dom["leaf_suffix"] not in w2["leaf_order"]]
        if not pool: return apply_revision(rng, w, dom, "value_change")
        e = rng.choice(pool); w2["leaf_order"].append(e)
        for rel in dom["leaf_rels"]:
            lo, hi, st = dom["ranges"][rel]
            w2["facts"][f"{e}|{rel}"] = {"v": rng.randrange(lo, hi + 1, st), "style": rng.randint(0, 1), "para": False,
                                         "scope": None, "deleted": False}
        low = [t for t in w2["agg_order"] if any(o in w2["leaf_order"][:-1] for o in w2["rules"][f"{t}|{dom['agg_rels'][0]}"]["operands"])]
        t = rng.choice(low)
        for rel in dom["agg_rels"]: w2["rules"][f"{t}|{rel}"]["operands"].append(e)
    elif rtype == "deletion":
        k = _pick_fact(rng, w2, dom); w2["facts"][k]["deleted"] = True
    elif rtype == "rule_change":
        ks = [k for k in w2["rules"] if k.split("|")[1] in dom["min_ok"]] or sorted(w2["rules"])
        k = rng.choice(sorted(ks)); w2["rules"][k]["op"] = "min" if w2["rules"][k]["op"] == "sum" else "sum"
    elif rtype == "paraphrase":
        for _ in range(rng.randint(1, 3)):
            k = _pick_fact(rng, w2, dom, agg_only=False); f = w2["facts"][k]
            if rng.random() < 0.3: f["para"] = True
            else: f["style"] = 1 - f["style"] % 2
        if rng.random() < 0.5:
            k = rng.choice(sorted(w2["rules"])); w2["rules"][k]["para"] = not w2["rules"][k]["para"]
    elif rtype in ("conflict", "supersession"):
        k = _pick_fact(rng, w2, dom); old = w2["facts"][k]["v"]
        w2["notes"].append({"key": k, "v": _new_value(rng, dom, k, old), "supersedes": rtype == "supersession", "old": old})
    elif rtype == "scope_change":
        k = _pick_fact(rng, w2, dom); w2["facts"][k]["scope"] = dom["scope"]
    elif rtype == "unrelated":
        if w2["ops"]:
            o = rng.choice(w2["ops"]); o["day"] = rng.choice([d for d in DAYS if d != o["day"]])
        else:
            w2["ops"].append({"entity": w2["leaf_order"][0], "day": "Friday"})
    return w2, rtype


# ---------------------------------------------------------------- scenario
def make_scenario(seed: int, idx: int, domain: str = "tech", rtype: str | None = None, split: str = "pilot",
                  depth: int | None = None, n_leaf: int | None = None) -> dict:
    rng = random.Random(seed * 100003 + idx)
    dom = DOMAINS[domain]
    n_leaf = n_leaf or rng.randint(4, 8)
    depth = depth or rng.choice([1, 2, 2, 3])
    rtype = rtype or ALL_TYPES[idx % len(ALL_TYPES)]
    w1 = build_world(rng, dom, depth, n_leaf)
    w2, actual = apply_revision(rng, w1, dom, rtype)
    types = [actual]
    if actual != "unrelated" and rng.random() < 0.3:
        w2, _ = apply_revision(rng, w2, dom, "unrelated"); types.append("unrelated")
    if rtype == "multi_hop" and actual == "value_change": types = ["multi_hop"] + types[1:]
    docs1, loc1 = render(w1, dom); docs2, loc2 = render(w2, dom)

    # queries
    derived = sorted(w1["rules"], key=lambda k: (-height(w1, k), k))
    qkeys = derived[:4] + rng.sample(derived[4:], min(2, max(len(derived) - 4, 0)))
    leaf_keys = sorted(k for k in w1["facts"] if k.split("|")[1] in dom["agg_rels"])
    direct = rng.sample(leaf_keys, min(3, len(leaf_keys)))
    qs = []
    def add(key, cat):
        e, r = key.split("|", 1)
        o, n = gold_eval(w1, e, r), gold_eval(w2, e, r)
        anc = {key} | gold_ancestors(w1, key) | gold_ancestors(w2, key)
        s1, s2 = _sig_table(w1), _sig_table(w2)
        changed = {k for k in set(s1) | set(s2) if s1.get(k) != s2.get(k)}
        changed_keys = {k[5:] if k.startswith("rule:") else k for k in changed}
        ev = []
        def ev_of(wx, locx, kk):
            if kk in wx["rules"]:
                ev.append(locx[f"rule:{kk}"][0]); r2 = kk.split("|")[1]
                for oo in wx["rules"][kk]["operands"]: ev_of(wx, locx, f"{oo}|{r2}")
            elif f"fact:{kk}" in locx: ev.append(locx[f"fact:{kk}"][0])
            for i, nn in enumerate(wx["notes"]):
                if nn["key"] == kk: ev.append(locx[f"note:{i}"][0])
        ev_of(w2, loc2, key)
        qs.append({"qid": f"q{len(qs) + 1}", "text": f"What is the {r} of {e}?", "key": key, "category": cat,
                   "depth": max(height(w1, key), height(w2, key)), "old": o, "new": n,
                   "gold_impact": "affected" if (o["state"], o["value"]) != (n["state"], n["value"]) else "unaffected",
                   "dependency_impacted": bool(anc & changed_keys), "evidence_new": sorted(set(ev))})
    for k in qkeys: add(k, "derived" if height(w1, k) == 1 else "multi_hop")
    touched = {k for k in _sig_table(w2) if _sig_table(w1).get(k) != _sig_table(w2).get(k)}
    for k in direct: add(k, "direct")
    # one unrelated direct question about an untouched fact if available
    untouched = [k for k in leaf_keys if k not in touched and k not in direct]
    if untouched: add(rng.choice(untouched), "unrelated")
    amb_rel = [r for r in dom["leaf_rels"] if r not in dom["agg_rels"]]
    if amb_rel: add(f"{w1['top']}|{amb_rel[0]}", "ambiguous")

    def gold_facts(w):
        out = []
        for k, v in sorted(statements(w).items()):
            e, r = k.split("|", 1)
            out += [{"entity": e, "relation": r, "value": float(s["v"]), "unit": RELATIONS[r]["unit"],
                     "scope": s["scope"], "supersedes": s["supersedes"]} for s in v]
        return out
    def gold_rules(w):
        return [{"target": k.split("|")[0], "relation": k.split("|")[1], "op": r["op"], "operands": r["operands"],
                 "form": "broad" if r["para"] else "basic"} for k, r in sorted(w["rules"].items())]
    def gold_edges(w):
        return [{"source": f"{o}|{k.split('|')[1]}", "target": k, "type": r["op"],
                 "extractable_by_basic": not r["para"]} for k, r in sorted(w["rules"].items()) for o in r["operands"]]
    return {
        "scenario_id": f"{domain}_{split}_{idx:03d}", "domain": domain, "split": split,
        "revision_types": types, "difficulty": {"depth": height(w1, w1["top"]), "n_leaf": len(w1["leaf_order"])},
        "documents": {"v1": docs1, "v2": docs2},
        "gold_facts": {"v1": gold_facts(w1), "v2": gold_facts(w2)},
        "gold_rules": {"v1": gold_rules(w1), "v2": gold_rules(w2)},
        "gold_edges": {"v1": gold_edges(w1), "v2": gold_edges(w2)},
        "queries": qs,
        "annotation": {"status": "synthetic_unreviewed", "annotators": [], "adjudicated": False,
                       "notes": "Gold derived by construction from a latent world model; needs human review "
                                "before it is used for any benchmark claim."},
    }


def make_dataset(n: int, domain: str = "tech", seed: int = 0, split: str = "pilot", types: List[str] | None = None) -> List[dict]:
    out = []
    for i in range(n):
        s = make_scenario(seed, i, domain, rtype=(types[i % len(types)] if types else None), split=split)
        s["split"] = ["dev"] * 4 + ["calib"] * 3 + ["test"] * 3 if False else s["split"]
        out.append(s)
    return out


def assign_splits(scs: List[dict]) -> List[dict]:
    """dev 40% / calibration 30% / test 30% by index (stratified by revision type via round-robin ordering)."""
    for i, s in enumerate(scs):
        s["split"] = ["dev", "dev", "dev", "dev", "calib", "calib", "calib", "test", "test", "test"][i % 10]
    return scs
