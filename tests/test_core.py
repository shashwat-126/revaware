import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from revaware.ingestion.version_store import Corpus, VersionStore
from revaware.revisions.change_detection import diff_corpora
from revaware.graph.dependency_graph import DependencyGraph
from revaware.graph.graph_validation import corrupt_graphs, validate_graph
from revaware.schemas import Edge, Fact, Rule, AnswerRecord, key_of, split_key
from revaware.extraction.pipeline import Extractor
from revaware.retrieval import build_retriever

D1 = {"services": "## A Service\nThe capacity of A Service is 100 requests per second.\n\n## B Service\nB Service supports 50 requests per second.",
      "architecture": "## Top\nThe total capacity of Top is the sum of the capacity of A Service and B Service."}


def test_chunk_ids_and_hash_diff():
    old = Corpus.from_docs("v1", D1)
    d2 = dict(D1); d2["services"] = d2["services"].replace("100", "120")
    new = Corpus.from_docs("v2", d2)
    d = diff_corpora(old, new)
    assert old.chunks["services#0"].text.startswith("## A Service")
    assert d.modified == [("services#0", "services#0")] and not d.added and not d.deleted
    assert ("architecture#0", "architecture#0") in d.unchanged


def test_added_and_deleted_chunks():
    old = Corpus.from_docs("v1", D1)
    d2 = dict(D1); d2["services"] = D1["services"].split("\n\n")[0]                 # drop last paragraph
    d2["notes"] = "## N\nA new document appears."
    d = diff_corpora(old, Corpus.from_docs("v2", d2))
    assert d.deleted == ["services#1"] and d.added == ["notes#0"] and not d.modified


def test_version_store_is_immutable():
    vs = VersionStore(); vs.add_version("v1", D1)
    try:
        vs.add_version("v1", D1); assert False
    except ValueError:
        pass
    assert vs.latest.version_id == "v1" and vs.previous("v1") is None


def test_extraction_levels_and_graph():
    c = Corpus.from_docs("v1", D1)
    ex = Extractor("broad").corpus(c)
    assert {f.key: f.value for f in ex.facts} == {"A Service|capacity": 100.0, "B Service|capacity": 50.0}
    assert ex.rules[0].op == "sum" and ex.rules[0].operands == ["A Service", "B Service"]
    g = DependencyGraph.from_extraction("v1", ex.facts, ex.rules)
    assert g.ancestors("Top|capacity") == {"A Service|capacity", "B Service|capacity"}
    assert g.depth("Top|capacity") == 1 and validate_graph(g) == []


def test_graph_rejects_cycles_and_corruption_is_deterministic():
    g = DependencyGraph()
    assert g.add_edge(Edge("a|x", "b|x", "sum", "s")) and not g.add_edge(Edge("b|x", "a|x", "sum", "s"))
    c = Corpus.from_docs("v1", D1); ex = Extractor("broad").corpus(c)
    g = DependencyGraph.from_extraction("v1", ex.facts, ex.rules)
    a1, _ = corrupt_graphs(g, g, drop_rate=0.5, seed=3); a2, _ = corrupt_graphs(g, g, drop_rate=0.5, seed=3)
    assert a1.edge_set() == a2.edge_set()
    assert corrupt_graphs(g, g, drop_rate=1.0)[0].edge_set() == set()


def test_retrievers_return_chunk_ids():
    c = Corpus.from_docs("v1", D1)
    for name in ("bm25", "dense", "hybrid"):
        for rr in (False, True):
            hits = build_retriever(name, c, rr).search("capacity A Service", 2)
            assert "services#0" in [h[0] for h in hits]


def test_record_roundtrip():
    a = AnswerRecord("q1", "What is the capacity of A?", key_of("A", "capacity"), "value", 3.0, "direct")
    assert a.signature() == ("value", 3.0) and split_key(a.key) == ("A", "capacity")
    assert AnswerRecord(**a.to_dict()).signature() == a.signature()


def test_thousands_separator_is_parsed_not_truncated():
    """Regression: '1,200 dollars' used to be read as 200 (silent wrong value)."""
    from revaware.engine.update_engine import UpdateEngine
    for doc in ("Atlas Cache costs 1,200 dollars per month.", "Atlas Cache is billed at 1,200 dollars monthly."):
        r = UpdateEngine().bootstrap("v1", {"d": doc}, {"q": "What is the cost of Atlas Cache?"})[0]
        assert (r.state, r.value) == ("value", 1200.0)
