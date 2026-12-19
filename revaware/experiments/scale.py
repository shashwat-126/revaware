"""Scalable synthetic scenarios for load/profiling tests: n_leaf entities, clusters of `group_size`, pipelines of `group_size`
clusters (dependency depth 3), a small fraction of leaves changed in v2. Gold is exact because the structure is known."""
from __future__ import annotations
import random
from typing import Dict, List

A = ["Alpha", "Bravo", "Cobalt", "Delta", "Ember", "Fjord", "Garnet", "Helix", "Indigo", "Juniper", "Krypton", "Lumen", "Marble", "Nimbus", "Onyx", "Pylon",
     "Quartz", "Raven", "Sierra", "Topaz", "Umber", "Vertex", "Willow", "Xenon", "Yonder", "Zephyr", "Argon", "Birch", "Cedar", "Dune", "Elm", "Flint",
     "Grove", "Harbor", "Iris", "Jade", "Kelp", "Lotus", "Maple", "Nova"]
B = ["Node", "Unit", "Cell", "Link", "Core", "Relay", "Gate", "Port", "Node2", "Rack", "Pod", "Lane", "Edge", "Spoke", "Mast", "Bay", "Dock", "Pier", "Slot", "Wing",
     "Arc", "Band", "Coil", "Disc", "Fold", "Grid", "Hook", "Jack", "Knot", "Loop", "Mesh", "Nest", "Orb", "Peak", "Reef", "Seam", "Tier", "Vane", "Weld", "Yard"]
MAX_LEAF = len(A) * len(B)
UNIT, REL = "requests per second", "capacity"


def _lst(xs: List[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def make_scaled_scenario(n_leaf: int = 100, group_size: int = 5, change_frac: float = 0.05, n_queries: int = 40, seed: int = 0) -> Dict:
    assert 1 <= n_leaf <= MAX_LEAF, f"n_leaf must be 1..{MAX_LEAF}"
    rng = random.Random(seed)
    names = [f"{A[i // len(B)]} {B[i % len(B)]}" for i in range(n_leaf)]
    cap1 = {n: rng.randint(50, 900) for n in names}
    changed = set(rng.sample(names, max(1, int(change_frac * n_leaf)))); cap2 = {n: (cap1[n] + rng.randint(20, 300) if n in changed else cap1[n]) for n in names}
    clusters = {f"Cluster G{i}": names[i * group_size:(i + 1) * group_size] for i in range((n_leaf + group_size - 1) // group_size)}
    cl = list(clusters)
    pipes = {f"Pipeline P{i}": cl[i * group_size:(i + 1) * group_size] for i in range((len(cl) + group_size - 1) // group_size)}
    leaf_sent = lambda n, c: f"{n} supports {c} requests per second"
    docs: Dict[str, Dict[str, str]] = {"v1": {}, "v2": {}}; where: Dict[str, str] = {}
    def put(v, doc, paras): docs[v][doc] = "\n\n".join(paras) + "\n"
    for v, cap in (("v1", cap1), ("v2", cap2)):
        for d in range(0, n_leaf, 40):
            chunk = names[d:d + 40]; put(v, f"leaves_{d // 40:03d}", [f"## {n}\n{leaf_sent(n, cap[n])}." for n in chunk])
        put(v, "clusters", [f"## {c}\nThe total capacity of {c} is the sum of the capacity of {_lst(m)}." for c, m in clusters.items()])
        put(v, "pipelines", [f"## {p}\nThe total capacity of {p} is the sum of the capacity of {_lst(m)}." for p, m in pipes.items()])
    val = lambda cap: {**cap, **{c: sum(cap[m] for m in ms) for c, ms in clusters.items()}}
    v1, v2 = val(cap1), val(cap2)
    for p, cs in pipes.items(): v1[p], v2[p] = sum(v1[c] for c in cs), sum(v2[c] for c in cs)
    parent = {m: c for c, ms in clusters.items() for m in ms}; parent.update({c: p for p, cs in pipes.items() for c in cs})
    def impacted(k):
        while k not in changed and k in parent and False: pass
        stack = [k]
        while stack:
            x = stack.pop()
            if x in changed: return True
            stack += clusters.get(x, []) + pipes.get(x, [])
        return False
    depth = lambda k: 2 if k in pipes else 1 if k in clusters else 0
    chosen = list(changed)[: n_queries // 2]
    chosen += [parent[n] for n in chosen if n in parent][: n_queries // 4] + [parent[parent[n]] for n in chosen if n in parent and parent[n] in parent][: n_queries // 8]
    chosen += rng.sample([n for n in names if n not in changed], min(max(0, n_queries - len(chosen)), n_leaf - len(changed)))
    queries, seen = [], set()
    for k in chosen:
        if k in seen: continue
        seen.add(k); aff = v1[k] != v2[k]
        queries.append(dict(qid=f"q{len(queries) + 1}", text=f"What is the {REL} of {k}?", key=f"{k}|{REL}", category="direct" if depth(k) == 0 else "derived" if depth(k) == 1 else "multi_hop",
                            depth=depth(k), old=dict(state="value", value=float(v1[k]), reason="scaled"), new=dict(state="value", value=float(v2[k]), reason="scaled"),
                            gold_impact="affected" if aff else "unaffected", dependency_impacted=impacted(k), evidence_new=[]))
    rules = [dict(target=t, relation=REL, op="sum", operands=ops, form="broad", doc="", chunk_id="", span="") for t, ops in {**clusters, **pipes}.items()]
    edges = [dict(source=f"{o}|{REL}", target=f"{r['target']}|{REL}", type="sum", extractable_by_basic=True) for r in rules for o in r["operands"]]
    return dict(scenario_id=f"scaled_{n_leaf}_{seed}", domain="tech", split="dev", revision_types=["value_change"], difficulty=dict(depth=3, n_leaf=n_leaf), documents=docs,
                gold_facts=dict(v1=[], v2=[]), gold_rules=dict(v1=rules, v2=rules), gold_edges=dict(v1=edges, v2=edges), queries=queries,
                annotation=dict(status="synthetic_scale", annotators=["generator"], adjudicated=False, notes="load/profiling scenario; exact gold by construction"))
