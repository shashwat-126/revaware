import os, sys, copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from revaware.scenarios import load_scenarios
from revaware.experiments.context import Context, RunConfig
from revaware.experiments.baselines import standard_methods
from revaware.experiments.run import run_methods
from revaware.graph.knowledge_graph import build_knowledge_graph
from revaware.graph.dependency_graph import DependencyGraph
from revaware.graph.graph_validation import verify_edges, corrupt_graphs
from revaware.schemas import Edge
from revaware.extraction.candidate_edges import candidate_edges
from revaware.extraction.pipeline import Extractor
from revaware.ingestion.version_store import Corpus

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "scenarios")


def _sc(d, sid): return [s for s in load_scenarios(os.path.join(ROOT, d)) if s.scenario_id == sid][0]
V2 = dict(reader_level="robust", graph_level="robust", normalize_queries=True)


def _kg(sc):
    ctx = Context(sc, RunConfig(**V2))
    ans = ctx.initial_answers()
    kg = build_knowledge_graph({"v1": ctx.old, "v2": ctx.new}, {"v1": ctx.old_ext, "v2": ctx.new_ext},
                               {"v1": ctx.old_graph, "v2": ctx.new_graph}, ans, versions=["v1", "v2"])
    return kg


def test_edge_status_semantics():
    g = DependencyGraph()
    g.add_edge(Edge("a|x", "b|x", "sum", "s"))
    g.add_edge(Edge("c|x", "b|x", "possible_dependency", "s2", "m", "uncertain"))
    assert g.ancestors("b|x") == {"a|x"} and g.ancestors("b|x", include_uncertain=True) == {"a|x", "c|x"}
    assert g.edge_set() == {("a|x", "b|x")} and g.uncertain_edge_set() == {("c|x", "b|x")}
    g.set_status("a|x", "b|x", "rejected")
    assert g.ancestors("b|x") == set() and g.edges[("a|x", "b|x")].status == "rejected"      # kept for audit, ignored in closures
    assert not DependencyGraph().add_edge(Edge("a|x", "a|x", "sum", "s"))


def test_knowledge_graph_valid_and_each_defect_is_detected():
    kg = _kg(_sc("natural", "nat_faq_01"))
    assert kg.validate(["v1", "v2"]) == []
    types = {e["type"] for e in kg.edges}
    assert {"CONTAINS", "DERIVED_FROM", "SUPPORTED_BY", "ANSWERS", "SUPERSEDES", "CONTRADICTS"} <= types   # conflict scenario has a contradiction
    def codes(k): return {i["code"] for i in k.validate(["v1", "v2"])}
    k = copy.deepcopy(kg); k.edges.append(dict(src="chunk:nope@v1", dst=k.edges[0]["dst"], type="CONTAINS")); assert "dangling_reference" in codes(k)
    k = copy.deepcopy(kg); e = next(x for x in k.edges if x["type"] == "CONTAINS"); k.add_edge(e["src"], e["dst"], "CONTAINS"); assert "duplicate_edge" in codes(k)
    k = copy.deepcopy(kg); ch = next(n for n, v in k.nodes.items() if v["type"] == "chunk" and v["version"] == "v2")
    dv = next(n for n, v in k.nodes.items() if v["type"] == "docver" and v["version"] == "v1"); k.add_edge(dv, ch, "CONTAINS"); assert "wrong_version_link" in codes(k)
    k = copy.deepcopy(kg); d = [n for n, v in k.nodes.items() if v["type"] == "derived" and v["version"] == "v1"][0]
    k.add_edge(d, d, "DERIVED_FROM", evidence="x"); assert "cycle" in codes(k)
    k = copy.deepcopy(kg); k.add_node("ans:zz@v1", "answer", version="v1", state="value"); assert "orphan_answer" in codes(k)
    k = copy.deepcopy(kg); k.add_node("chunk:lonely@v1", "chunk", version="v1"); assert "orphan_evidence" in codes(k)
    k = copy.deepcopy(kg); e = next(x for x in k.edges if x["type"] == "DERIVED_FROM"); e["evidence"] = ""; assert "untraceable_dependency" in codes(k)
    k = copy.deepcopy(kg); k.edges = [x for x in k.edges if x["type"] != "CONTRADICTS"]; assert "unmarked_contradiction" in codes(k)


def test_candidate_edges_only_for_rule_governed_targets_and_are_uncertain():
    c = Corpus.from_docs("v2", _sc("natural", "nat_policy_03").documents["v2"])
    ex = Extractor("robust").corpus(c)
    es = candidate_edges(c.chunk_list(), ex.rules, "v2")
    assert es and all(e.status == "uncertain" and e.target == "Family Bundle|claim limit" for e in es)
    assert {e.source for e in es} == {"Student Plan|claim limit"}
    # a join sentence about a target that has no derivation rule creates nothing
    c2 = Corpus.from_docs("v2", {"d": "## X\nQuinn Desk joined Ghost Group."})
    assert candidate_edges(c2.chunk_list(), [], "v2") == []


def test_verify_edges_rejects_injected_false_edges_but_keeps_real_ones():
    sc = _sc("natural", "nat_tech_04")
    ctx = Context(sc, RunConfig(**V2))
    og, ng = corrupt_graphs(ctx.raw_old_graph, ctx.raw_new_graph, 0.0, 1.0, seed=3)
    n_false = sum(e.method == "corruption" for e in og.edges.values()); assert n_false > 0
    rej = verify_edges(og, ctx.old)
    assert rej == n_false and og.edge_set() == ctx.raw_old_graph.edge_set()                  # exactly the injected ones are gone


def test_uncertain_edges_catch_changelog_membership_without_false_alarm_on_unrelated():
    for sid, d in (("nat_policy_03", "natural"), ("held_tech_04", "natural_heldout")):
        sc = _sc(d, sid)
        q, _ = run_methods([sc], [m for m in standard_methods() if m.name == "UncertaintyAware"], RunConfig(**V2, uncertain_edges=True))
        aff = [r for r in q if r["gold_impact"] == "affected"]
        assert aff and all(r["action"] != "retain" for r in aff), sid                       # no affected answer is retained
    q, _ = run_methods([_sc("natural", "nat_faq_02")], [m for m in standard_methods() if m.name == "UncertaintyAware"], RunConfig(**V2, uncertain_edges=True))
    assert all(r["action"] == "retain" for r in q)                                          # unrelated change: nothing re-checked
