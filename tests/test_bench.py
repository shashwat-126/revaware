import csv, json, os, subprocess
import pytest
from revaware.bench import load_bench, save_bench, score_submission, validate_item
from revaware.bench.annotate import adjudicate, agreement, export_sheet
from revaware.bench.convert import from_scenarios, write_manifest
from revaware.bench.mine import mine_git, heuristic_questions
from revaware.bench.submission import changed_lines, submission_from_llm_text_judge
from revaware.generation.llm_client import MockLLMClient
from revaware.scenarios import load_scenarios


def item(sid="s1", labels=("affected", "unaffected", "ambiguous")):
    return dict(bench_version="revimpact-0.1", scenario_id=sid, domain="d", split="dev",
                documents=dict(v1=dict(a="Limit is 10 units.\nOther line."), v2=dict(a="Limit is 12 units.\nOther line.")),
                questions=[dict(qid=f"q{i}", text=f"What is item {i}?", stored_answer_v1=dict(state="value", value=10, text=None), impact_label=l,
                                labels={"x": l}, label_source="human_single") for i, l in enumerate(labels)],
                provenance=dict(origin="authored", annotators=["x"], adjudicated=False, source={}))


def test_schema_rejects_bad_items():
    d = item(); assert validate_item(d) == []
    d["questions"][0]["impact_label"] = "maybe"; assert any("bad_label" in e for e in validate_item(d))
    d = item(); d["documents"]["v2"] = {}; assert any("bad_documents" in e for e in validate_item(d))
    d = item(); d["questions"][1]["qid"] = "q0"; assert any("duplicate_qid" in e for e in validate_item(d))
    d = item(); d["questions"][0].update(impact_label="affected", label_source="unlabelled"); assert any("label_without_source" in e for e in validate_item(d))


def test_convert_roundtrip(tmp_path):
    scs = load_scenarios("data/scenarios/natural")[:3]
    items = from_scenarios(scs, set_name="natural")
    save_bench(items, str(tmp_path)); man = write_manifest(items, str(tmp_path), "n")
    back = load_bench(str(tmp_path))
    assert len(back) == 3 and man["n_questions"] == sum(len(i["questions"]) for i in back)
    assert all(q["label_source"] == "ai_drafted" for i in back for q in i["questions"])      # never presented as human


def test_scorer_semantics():
    its = [item("s1"), item("s2")]
    dec = lambda f: dict(system="t", decisions=[dict(scenario_id=i["scenario_id"], qid=q["qid"], action=f(q)) for i in its for q in i["questions"]])
    never = score_submission(its, dec(lambda q: "retain"), bootstrap=0)
    assert never["false_retention"] == 1.0 and never["ambiguous_retained"] == 1.0 and never["work_rate"] == 0.0
    always = score_submission(its, dec(lambda q: "recompute"), bootstrap=0)
    assert always["false_retention"] == 0.0 and always["unnecessary_update"] == 1.0
    oracle = score_submission(its, dec(lambda q: "recompute" if q["impact_label"] != "unaffected" else "retain"), bootstrap=0)
    assert oracle["false_retention"] == 0.0 and oracle["unnecessary_update"] == 0.0
    # omission is scored as retain and reported
    part = score_submission(its, dict(system="t", decisions=dec(lambda q: "recompute")["decisions"][:3]), bootstrap=0)
    assert part["missing_decisions"] == 3 and part["false_retention"] > 0
    with pytest.raises(ValueError): score_submission(its, dict(system="t", decisions=[dict(scenario_id="s1", qid="q0", action="skip")]))
    # unlabelled items are never scored
    u = item("s3"); u["questions"][0].update(impact_label=None, label_source="unlabelled", labels={})
    assert score_submission([u], dec(lambda q: "retain") | dict(decisions=[]), bootstrap=0)["scored_items"] == 2


def test_scorer_bootstrap_interval_and_risk_metrics():
    its = [item(f"s{i}") for i in range(10)]
    sub = dict(system="r", decisions=[dict(scenario_id=i["scenario_id"], qid=q["qid"], action="recompute" if q["impact_label"] == "affected" else "retain",
                                           risk=0.9 if q["impact_label"] == "affected" else 0.1) for i in its for q in i["questions"]])
    r = score_submission(its, sub, bootstrap=200)
    assert r["ece"] == pytest.approx(0.1, abs=1e-9) and r["safety_work_curve"] and r["ci95"]["false_retention"][0] == 0.0


def test_text_judge_fails_safe_and_reads_changed_lines():
    it = item()
    assert any("ADDED: Limit is 12 units." in c for c in changed_lines(it))
    sub = submission_from_llm_text_judge(MockLLMClient(lambda s, p: "no idea"), [it])
    assert all(d["action"] == "recompute" for d in sub["decisions"]) and sub["failures"]
    sub = submission_from_llm_text_judge(MockLLMClient(lambda s, p: json.dumps({"affected": False})), [it])
    assert all(d["action"] == "retain" for d in sub["decisions"])


def write_sheet(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, ["annotator", "scenario_id", "qid", "question", "stored_answer_v1", "changed_lines", "label", "new_answer_text", "confidence_1to3", "notes"]); w.writeheader()
        for ann, sid, qid, lab in rows: w.writerow(dict(annotator=ann, scenario_id=sid, qid=qid, label=lab))


def test_agreement_flags_identical_sheets_and_computes_kappa(tmp_path):
    rows = [("A", "s1", f"q{i}", ["affected", "unaffected"][i % 2]) for i in range(24)]
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    write_sheet(a, rows); write_sheet(b, rows)
    r = agreement(str(a), str(b))
    assert any("byte-identical" in w for w in r["warnings"]) and any("SUSPICIOUS" in w for w in r["warnings"]) and any("ambiguous" in w for w in r["warnings"])
    rows_b = [("B", s, q, (l if i % 4 else ("unaffected" if l == "affected" else "affected"))) for i, (_, s, q, l) in enumerate(rows)]
    write_sheet(b, rows_b)
    r = agreement(str(a), str(b))
    assert not any("byte-identical" in w for w in r["warnings"]) and 0 < r["cohen_kappa"] < 1 and len(r["disagreements"]) == 6


def test_adjudication_never_guesses(tmp_path):
    its = [item("s1")]
    save_bench(its, str(tmp_path / "b"))
    a, b, adj = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "adj.csv"
    write_sheet(a, [("A", "s1", "q0", "affected"), ("A", "s1", "q1", "affected"), ("A", "s1", "q2", "ambiguous")])
    write_sheet(b, [("B", "s1", "q0", "affected"), ("B", "s1", "q1", "unaffected"), ("B", "s1", "q2", "ambiguous")])
    out, rep = adjudicate(load_bench(str(tmp_path / "b")), str(a), str(b))
    q = {x["qid"]: x for x in out[0]["questions"]}
    assert rep == dict(agreed=2, adjudicated=0, unresolved=1, skipped=0)
    assert q["q1"]["impact_label"] is None and q["q1"]["label_source"] == "unlabelled"        # disagreement without adjudicator -> unresolved
    assert q["q0"]["label_source"] == "human_adjudicated"
    write_sheet(adj, [("C", "s1", "q1", "affected")])
    out, rep = adjudicate(load_bench(str(tmp_path / "b")), str(a), str(b), str(adj))
    assert rep["adjudicated"] == 1 and {x["qid"]: x for x in out[0]["questions"]}["q1"]["impact_label"] == "affected"
    assert out[0]["provenance"]["adjudicated"] is True


def test_export_sheet_is_blind(tmp_path):
    save_bench([item("s1")], str(tmp_path / "b"))
    n = export_sheet(load_bench(str(tmp_path / "b")), str(tmp_path / "x.csv"), "alice", only_unadjudicated=False)
    rows = list(csv.DictReader(open(tmp_path / "x.csv")))
    assert n == 3 and all(r["label"] == "" and r["annotator"] == "alice" for r in rows)
    assert "label_source" not in open(tmp_path / "x.csv").read()          # the blind sheet carries no label metadata


def git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})


def test_miner_on_a_real_git_history(tmp_path):
    repo = tmp_path / "r"; repo.mkdir(); git(repo, "init", "-q")
    body = lambda n, t: f"# Limits\n\nThe API allows up to {n} requests per minute for each key on the standard plan.\n\nRequests time out after {t} seconds when the server is busy and the queue is full.\n" + "Filler sentence about nothing in particular. " * 8
    for n, t, msg in [(60, 30, "initial"), (100, 30, "raise rate limit"), (100, 30, "typo only"), (100, 45, "raise timeout")]:
        (repo / "limits.md").write_text(body(n, t) + (" typo" if msg == "typo only" else ""))
        git(repo, "add", "."); git(repo, "commit", "-q", "-m", msg)
    items = mine_git(str(repo), ["*.md"], max_pairs=10, source_name="local-test")
    subs = {i["provenance"]["source"]["commit_subject"] for i in items}
    assert subs == {"raise rate limit", "raise timeout"}                      # the typo-only commit has no changed number
    assert all(q["impact_label"] is None and q["label_source"] == "unlabelled" for i in items for q in i["questions"])
    assert all(i["provenance"]["origin"] == "mined" and i["provenance"]["source"]["questions_drafted_by"] == "heuristic" for i in items)
    assert not [e for i in items for e in validate_item(i)]
    assert heuristic_questions("Too short.") == []
    assert len(heuristic_questions("The service keeps data for 30 days after the account is closed by the owner.")) == 1


def test_miner_filters_noise_and_any_change_mode(tmp_path):
    from revaware.bench.mine import numeric_change, prose_change
    assert not numeric_change(["See [x](https://a.io/v1.2/page)."], ["See [x](https://a.io/v2.0/page) for details."])      # link targets ignored
    assert not numeric_change(["weight: 10"], ["weight: 20"])                                                                  # front matter ignored
    assert numeric_change(["Up to 60 requests per minute."], ["Up to 100 requests per minute."])
    assert not prose_change(["a long line that was"], ["a long line that was"])                                                # re-wrap / identical
    assert prose_change(["Support for Gopher is available."], ["Support for Gopher was removed in this release."])
    repo = tmp_path / "r"; repo.mkdir(); git(repo, "init", "-q")
    base = "# Notes\n\nThe feature is available to all customers on every plan in every region we operate in.\n" + "Filler sentence about nothing in particular. " * 8
    (repo / "n.md").write_text(base); git(repo, "add", "."); git(repo, "commit", "-q", "-m", "one")
    (repo / "n.md").write_text(base.replace("is available to all customers", "was withdrawn for all customers")); git(repo, "add", "."); git(repo, "commit", "-q", "-m", "withdraw")
    assert mine_git(str(repo), ["*.md"]) == []                                         # no number changed -> default skips it
    assert len(mine_git(str(repo), ["*.md"], require_numeric=False)) == 1              # --any-change keeps it for human labelling
