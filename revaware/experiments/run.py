"""Experiment runner.  python -m revaware.experiments.run --data data/scenarios/pilot --out outputs/pilot_run"""
from __future__ import annotations
import argparse, collections, contextlib, json, os, sys, time
from typing import Dict, List, Optional
from ..cost import CostMeter
from ..evaluation.answer_metrics import answer_metrics
from ..evaluation.cost_metrics import cost_summary, savings_vs
from ..evaluation.extraction_metrics import score_facts, span_accuracy
from ..evaluation.failure_analysis import categorize, failure_table
from ..evaluation.graph_metrics import path_recall, score_edges
from ..evaluation.impact_metrics import impact_metrics
from ..graph.dependency_graph import DependencyGraph
from ..impact.decision_log import DecisionLog
from ..ingestion.version_store import Corpus
from ..scenarios import load_scenarios
from ..storage.experiment_store import ExperimentStore
from ..validation.answer_validator import answer_matches
from ..validation.evidence_validator import validate_citations
from . import statistics as st
from .ablations import fit_risk_model, signal_ablations, uncertainty_policy_variants
from .baselines import (CurrentSelective, FullRefresh, ConventionalRAG, OracleImpactSet, ProvenanceOnly,
                        UncertaintyAware, NoUpdate, standard_methods)
from .context import Context, RunConfig
from ..impact.uncertainty_policy import UncertaintyConfig
from ..extraction.resolve import authority_policy


# ----------------------------------------------------------------- core
def run_methods(scenarios, methods, cfg: RunConfig, llm=None, decision_log: Optional[DecisionLog] = None, extract_llm=None):
    qrows, srows = [], []
    for sc in scenarios:
        ctx = Context(sc, cfg, llm, extract_llm)
        gold = {q["qid"]: q for q in sc.queries}
        added = set(ctx.diff.added)
        guard = authority_policy(lambda f: 1 if (f.version_id == "v2" and f.chunk_id in added) else 2) if cfg.distrust_added_chunks else contextlib.nullcontext()
        with guard:
          _run_scenario(sc, ctx, gold, methods, qrows, srows, cfg, decision_log)
    return qrows, srows


def _run_scenario(sc, ctx, gold, methods, qrows, srows, cfg, decision_log):
    if True:
        for m in methods:
            ctx.reset_cost()
            init = ctx.initial_answers()
            t0 = time.perf_counter()
            final, dec = m.update(ctx, init)
            ctx.cost.wall_s += time.perf_counter() - t0
            for qid, a in final.items():
                g = gold[qid]; d = dec[qid]
                correct = answer_matches(a.state, a.value, g["new"])
                same_as_old = a.signature() == init[qid].signature()
                ev_ok, _ = validate_citations(a.citations, ctx.new)
                row = dict(method=m.name, scenario_id=sc.scenario_id, domain=sc.domain, split=sc.split,
                           revision_types="|".join(sc.revision_types), qid=qid, category=g["category"], depth=g["depth"],
                           gold_impact=g["gold_impact"], gold_dep_impacted=g["dependency_impacted"], gold_state=g["new"]["state"],
                           gold_value=g["new"]["value"], init_correct=answer_matches(init[qid].state, init[qid].value, g["old"]),
                           final_state=a.state, final_value=a.value, correct=correct, stale=(not correct) and same_as_old,
                           impact=d.impact, action=d.action, outcome=d.outcome, evidence_valid=ev_ok,
                           gap_or_missing=bool(d.signals.get("gap")), key_parsed=("|" in init[qid].key), reasons=";".join(d.reasons))
                qrows.append(row)
                if decision_log is not None:
                    decision_log.add(sc.scenario_id, m.name, d, {"gold_impact": g["gold_impact"], "correct": correct})
            c = ctx.cost.to_dict()
            srows.append(dict(method=m.name, scenario_id=sc.scenario_id, domain=sc.domain, revision_types="|".join(sc.revision_types), **c))
    return qrows, srows


def aggregate(qrows: List[dict], srows: List[dict]) -> Dict[str, float]:
    out = {}
    out.update(answer_metrics(qrows)); out.update(impact_metrics(qrows)); out.update(cost_summary(srows))
    by = collections.defaultdict(lambda: [0, 0, 0])
    for r in qrows:
        b = by[r["scenario_id"]]; b[0] += 1; b[1] += r["correct"]; b[2] += r["stale"]
    ids = sorted(by)
    n = [by[i][0] for i in ids]
    for name, j in (("answer_correctness", 1), ("stale_answer_rate", 2)):
        p, lo, hi = st.bootstrap_ratio([by[i][j] for i in ids], n)
        out[f"{name}_ci_lo"], out[f"{name}_ci_hi"] = lo, hi
    tok = {r["scenario_id"]: r["total_tokens"] for r in srows}
    p, lo, hi = st.bootstrap_mean([tok[i] for i in ids if i in tok])
    out["total_tokens_ci_lo"], out["total_tokens_ci_hi"] = lo, hi
    out["n_scenarios"] = len(ids)
    return out


def table(qrows, srows, group_cols=("method",), extra=None) -> List[dict]:
    """Aggregate by arbitrary query-row columns."""
    keyf = lambda r: tuple(r[c] for c in group_cols)
    qg, sg = collections.defaultdict(list), collections.defaultdict(list)
    for r in qrows: qg[keyf(r)].append(r)
    for r in srows:
        if all(c in r for c in group_cols): sg[keyf(r)].append(r)
    rows = []
    for k, qs in sorted(qg.items(), key=lambda x: str(x[0])):
        ss = sg.get(k) or [s for s in srows if s["method"] == k[0] and s["scenario_id"] in {q["scenario_id"] for q in qs}]
        rows.append({**dict(zip(group_cols, k)), **(extra or {}), **aggregate(qs, ss)})
    return rows


def explode_types(qrows):
    out = []
    for r in qrows:
        for t in r["revision_types"].split("|"): out.append({**r, "revision_type": t})
    return out


def explode_srows(srows):
    return srows


# --------------------------------------------------------- experiments
def exp0_components(scenarios) -> List[dict]:
    rows = []
    from ..extraction.pipeline import Extractor
    for level in ("basic", "broad", "robust"):
        ex = Extractor(level)
        for sc in scenarios:
            for v in ("v1", "v2"):
                corpus = Corpus.from_docs(v, sc.documents[v]); e = ex.corpus(corpus)
                fm = score_facts(e.facts, sc.gold_facts[v])
                g = DependencyGraph.from_extraction(v, e.facts, e.rules)
                gm = score_edges(g.edge_set(), sc.gold_edges[v])
                rows.append(dict(level=level, scenario_id=sc.scenario_id, version=v, domain=sc.domain,
                                 revision_types="|".join(sc.revision_types),
                                 **{f"fact_{k}": x for k, x in fm.items()}, span_accuracy=span_accuracy(e.facts, corpus),
                                 **{f"edge_{k}": x for k, x in gm.items()}, path_recall=path_recall(g.edge_set(), sc.gold_edges[v])))
    return rows


def summarize_components(rows):
    out = []
    for level in ("basic", "broad", "robust"):
        for dom in sorted({r["domain"] for r in rows}):
            rs = [r for r in rows if r["level"] == level and r["domain"] == dom]
            if not rs: continue
            def tot(k): return sum(r[k] for r in rs)
            tp, npred, ngold = tot("fact_tp"), tot("fact_n_pred"), tot("fact_n_gold")
            p, rc = tp / max(npred, 1), tp / max(ngold, 1)
            m = lambda k: sum(r[k] for r in rs) / len(rs)
            out.append(dict(level=level, domain=dom, n=len(rs), fact_precision=p, fact_recall=rc,
                            fact_f1=2 * p * rc / (p + rc) if p + rc else 0, scope_recall=m("fact_scope_recall"),
                            span_accuracy=m("span_accuracy"), edge_precision=m("edge_precision"), edge_recall=m("edge_recall"),
                            edge_f1=m("edge_f1"), path_recall=m("path_recall")))
    return out


def with_savings(rows: List[dict], base="FullRefresh") -> List[dict]:
    b = next((r for r in rows if r["method"] == base), None)
    for r in rows:
        r["token_savings_vs_full_refresh"] = savings_vs(b["total_tokens"], r["total_tokens"]) if b else float("nan")
    return rows


def paired_vs_full(qrows, base="FullRefresh") -> List[dict]:
    per = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for r in qrows:
        c = per[r["method"]][r["scenario_id"]]; c[0] += r["correct"]; c[1] += 1
    out = []
    if base not in per: return out
    ids = sorted(per[base])
    for m in per:
        a = [per[m][i][0] / per[m][i][1] for i in ids]; b = [per[base][i][0] / per[base][i][1] for i in ids]
        d, lo, hi = st.bootstrap_paired_diff(a, b)
        out.append(dict(method=m, vs=base, mean_diff_correctness=d, ci_lo=lo, ci_hi=hi, n_scenarios=len(ids)))
    return out


class Runner:
    def __init__(self, scenarios, out_dir, seeds=3, bench=None, llm=None, llm_subset=20):
        self.sc, self.store, self.seeds, self.bench, self.llm, self.llm_subset = scenarios, ExperimentStore(out_dir), seeds, bench, llm, llm_subset
        self.log = DecisionLog(); self.results: Dict[str, List[dict]] = {}

    def save(self, name, rows):
        self.results[name] = rows; self.store.write_csv(name + ".csv", rows); return rows

    def exp1(self):
        q, s = run_methods(self.sc, standard_methods(), RunConfig(), decision_log=self.log)
        self.q1, self.s1 = q, s
        self.store.write_csv("query_rows_exp1.csv", q)
        self.save("exp1_baselines", with_savings(table(q, s)))
        self.save("exp1_paired_vs_fullrefresh", paired_vs_full(q))
        self.save("exp1_failure_analysis", failure_table(q))
        self.log.write(self.store.path("decisions.jsonl"))
        return q, s

    def exp2(self):
        rows = []
        meths = lambda: [CurrentSelective(), UncertaintyAware("RetainUnlessKnown", UncertaintyConfig(use_uncertainty=False)), UncertaintyAware(), FullRefresh()]
        for drop in (0.0, 0.1, 0.2, 0.3, 0.5):
            for seed in (range(self.seeds) if drop else [0]):
                q, s = run_methods(self.sc, meths(), RunConfig(edge_drop=drop, seed=seed))
                rows += table(q, s, extra={"edge_drop": drop, "seed": seed})
        return self.save("exp2_missing_edges", _avg_over_seeds(rows, "edge_drop"))

    def exp3(self):
        rows = []
        meths = lambda: [CurrentSelective(), UncertaintyAware("RetainUnlessKnown", UncertaintyConfig(use_uncertainty=False)), UncertaintyAware()]
        for fr in (0.0, 0.1, 0.25, 0.5):
            for seed in (range(self.seeds) if fr else [0]):
                q, s = run_methods(self.sc, meths(), RunConfig(false_edge=fr, seed=seed))
                rows += table(q, s, extra={"false_edge": fr, "seed": seed})
        return self.save("exp3_false_edges", _avg_over_seeds(rows, "false_edge"))

    def exp4(self):
        q = explode_types(self.q1)
        s = [dict(r, revision_type=t) for r in self.s1 for t in r["revision_types"].split("|")]
        sg = collections.defaultdict(list)
        for r in s: sg[(r["method"], r["revision_type"])].append(r)
        rows = []
        qg = collections.defaultdict(list)
        for r in q: qg[(r["method"], r["revision_type"])].append(r)
        for (m, t), qs in sorted(qg.items()):
            rows.append(dict(method=m, revision_type=t, **aggregate(qs, sg[(m, t)])))
        return self.save("exp4_revision_types", rows)

    def exp5(self):
        return self.save("exp5_dependency_depth", table(self.q1, self.s1, ("method", "depth")))

    def exp6(self):
        rows = []
        for ret in ("bm25", "dense", "hybrid"):
            for rr in (False, True):
                q, s = run_methods(self.sc, [FullRefresh(), ConventionalRAG(), ProvenanceOnly(), UncertaintyAware()], RunConfig(retrieval=ret, rerank=rr))
                rows += table(q, s, extra={"retrieval": ret, "rerank": rr})
        return self.save("exp6_retrieval", rows)

    def exp7(self):
        rows = []
        for mode in ("iterative", "oracle", "single_shot"):
            q, s = run_methods(self.sc, [FullRefresh(), ProvenanceOnly(), UncertaintyAware()], RunConfig(reader_mode=mode))
            rows += table(q, s, extra={"evidence": mode})
        return self.save("exp7_oracle_evidence", rows)

    def exp8(self):
        cal = [s for s in self.sc if s.split == "calib"]; test = [s for s in self.sc if s.split == "test"] or self.sc
        rm = None; fit_rows = []
        if cal:
            dl = DecisionLog()
            qc, _ = run_methods(cal, [UncertaintyAware("cal")], RunConfig(), decision_log=dl)
            gold = {(r["scenario_id"], r["qid"]): r["gold_impact"] for r in qc}
            for r in dl.rows:
                if r["impact"] != "affected":
                    fit_rows.append({"signals": r["signals"], "gold_affected": r["gold_impact"] == "affected"})
            rm = fit_rows and fit_risk_model(fit_rows)
        rows = []
        q, s = run_methods(test, uncertainty_policy_variants(), RunConfig())
        rows += table(q, s, extra={"policy": "baseline_rules", "t_val": ""})
        if rm:
            for t in (0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8):
                q, s = run_methods(test, [UncertaintyAware(f"RiskScore", UncertaintyConfig(risk_model=rm, t_val=t))], RunConfig())
                rows += table(q, s, extra={"policy": "risk_score", "t_val": t})
        q, s = run_methods(test, signal_ablations(), RunConfig())
        rows += table(q, s, extra={"policy": "signal_ablation", "t_val": ""})
        self.store.write_json("exp8_risk_model.json", {"weights": rm.w if rm else None, "bias": rm.b if rm else None,
                                                       "n_fit": len(fit_rows), "n_test_scenarios": len(test)})
        return self.save("exp8_uncertainty_policy", rows)

    def exp9(self):
        if self.llm is None:
            self.store.write_json("exp9_real_llm.json", {"status": "skipped", "reason": "no LLM client configured; run with --llm (needs ANTHROPIC_API_KEY and `pip install anthropic`)"})
            return []
        sub = self.sc[: self.llm_subset]
        q, s = run_methods(sub, [FullRefresh(), ProvenanceOnly(), UncertaintyAware()], RunConfig(), llm=self.llm)
        fails = getattr(self.llm, "failures", [])
        self.store.write_json("exp9_llm_meta.json", {"model": self.llm.model, "n_scenarios": len(sub), "api_failures": fails,
                                                      "status": "VALID" if not fails else "INVALID_API_FAILURES",
                                                      "cache_hits": getattr(self.llm, "hits", None), "cache_misses": getattr(self.llm, "misses", None)})
        if fails:
            print(f"\n*** WARNING: Exp 9 had {len(fails)} API failures. Its table is NOT a valid LLM result. First error: {fails[0]}\n")
        return self.save("exp9_real_llm", table(q, s, extra={"reader": f"llm:{self.llm.model}"}))

    def exp10(self):
        scs = self.bench or self.sc
        q, s = run_methods(scs, standard_methods(), RunConfig())
        return self.save("exp10_domains", table(q, s, ("method", "domain")))

    def all(self, which=None):
        which = which or ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"]
        if "0" in which: self.save("exp0_component_metrics_by_scenario", exp0_components(self.sc)); self.save("exp0_component_summary", summarize_components(self.results["exp0_component_metrics_by_scenario"]))
        need1 = any(x in which for x in ("1", "4", "5"))
        if need1: self.exp1()
        for k in ("2", "3", "4", "5", "6", "7", "8", "9", "10"):
            if k in which: getattr(self, "exp" + k)()
        write_summary(self)
        try: make_figures(self)
        except Exception as e: print("figures skipped:", e)


def _avg_over_seeds(rows, cond):
    g = collections.defaultdict(list)
    for r in rows: g[(r["method"], r[cond])].append(r)
    out = []
    for (m, c), rs in sorted(g.items()):
        num = {k: sum(r[k] for r in rs) / len(rs) for k in rs[0] if isinstance(rs[0][k], (int, float)) and k != "seed" and not isinstance(rs[0][k], bool)}
        out.append({"method": m, cond: c, "n_seeds": len(rs), **num})
    return out


# ------------------------------------------------------------ reporting
def _md(rows, cols, fmt="{:.3f}"):
    if not rows: return "_no rows_\n"
    h = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    f = lambda v: fmt.format(v) if isinstance(v, float) else str(v)
    return h + "\n".join("| " + " | ".join(f(r.get(c, "")) for c in cols) + " |" for r in rows) + "\n"


def write_summary(R: Runner):
    res, L = R.results, []
    L.append("# Run summary\n\n> Gold labels in synthetic scenarios are derived from a latent world model and are **unreviewed**. "
             "Results are pilot evidence about system behaviour on template-style text, not benchmark claims.\n")
    if "exp0_component_summary" in res:
        L.append("## Component diagnostics (extraction & graph vs gold)\n" + _md(res["exp0_component_summary"], ["level", "domain", "n", "fact_precision", "fact_recall", "fact_f1", "scope_recall", "edge_precision", "edge_recall", "path_recall"]))
    if "exp1_baselines" in res:
        L.append("## Exp 1 - baseline comparison (correctness-cost)\n" + _md(res["exp1_baselines"], ["method", "answer_correctness", "answer_correctness_ci_lo", "answer_correctness_ci_hi", "stale_answer_rate", "false_retention_rate", "unnecessary_recompute_rate", "recompute_rate", "revalidate_rate", "total_tokens", "token_savings_vs_full_refresh", "evidence_version_correctness"]))
        L.append(_md(res["exp1_paired_vs_fullrefresh"], ["method", "mean_diff_correctness", "ci_lo", "ci_hi"]))
    for name, cols in (("exp2_missing_edges", ["method", "edge_drop", "answer_correctness", "stale_answer_rate", "false_retention_rate", "impact_recall", "total_tokens"]),
                       ("exp3_false_edges", ["method", "false_edge", "answer_correctness", "stale_answer_rate", "unnecessary_recompute_rate", "total_tokens"]),
                       ("exp4_revision_types", ["method", "revision_type", "answer_correctness", "stale_answer_rate", "recompute_rate", "total_tokens"]),
                       ("exp5_dependency_depth", ["method", "depth", "answer_correctness", "stale_answer_rate", "total_tokens"]),
                       ("exp6_retrieval", ["method", "retrieval", "rerank", "answer_correctness", "total_tokens"]),
                       ("exp7_oracle_evidence", ["method", "evidence", "answer_correctness", "stale_answer_rate", "total_tokens"]),
                       ("exp8_uncertainty_policy", ["method", "policy", "t_val", "answer_correctness", "stale_answer_rate", "false_retention_rate", "recompute_rate", "revalidate_rate", "total_tokens"]),
                       ("exp10_domains", ["method", "domain", "answer_correctness", "stale_answer_rate", "total_tokens"])):
        if name in res: L.append(f"## {name}\n" + _md(res[name], cols))
    if "exp1_failure_analysis" in res:
        L.append("## Failure categories (Exp 1)\n" + _md(res["exp1_failure_analysis"], ["method", "category", "count"]))
    L.append(go_no_go(res))
    open(R.store.path("summary.md"), "w").write("\n".join(L))


def go_no_go(res) -> str:
    out = ["## Go / no-go checklist (auto-filled from this run; pilot-scale, synthetic gold)\n"]
    e1 = {r["method"]: r for r in res.get("exp1_baselines", [])}
    if not e1: return ""
    ua, fr, pv, cs = e1.get("UncertaintyAware"), e1.get("FullRefresh"), e1.get("ProvenanceOnly"), e1.get("CurrentSelective")
    f = lambda x: f"{x:.3f}"
    out.append(f"1. Prototype (CurrentSelective) correctness {f(cs['answer_correctness'])}, stale {f(cs['stale_answer_rate'])} vs FullRefresh {f(fr['answer_correctness'])} - "
               + ("fails in identifiable ways (see failure table)." if cs["answer_correctness"] < fr["answer_correctness"] - 0.01 else "no clear failure at this scale."))
    out.append("2. Novelty vs closest benchmarks: **requires the literature audit - not decidable from experiments.**")
    out.append(f"3. UncertaintyAware: correctness {f(ua['answer_correctness'])}, token savings vs FullRefresh {f(ua['token_savings_vs_full_refresh'])}.")
    out.append(f"4. vs ProvenanceOnly: correctness {f(ua['answer_correctness'])} vs {f(pv['answer_correctness'])}; tokens {ua['total_tokens']:.0f} vs {pv['total_tokens']:.0f}. "
               "Robustness to missing/false edges: see exp2/exp3.")
    out.append("5. Consistency across revision types / held-out scenarios: see exp4 and exp8 (test split only).")
    out.append("6. Reproducibility: run_config.json stores config + dataset hash; all runs are deterministic offline.")
    out.append("7. Distinctness after literature comparison: **open.**")
    out.append("\nCaveat: revalidation correctness uses an exact incrementally-maintained fact index (an idealised verifier); an LLM judge would add error. "
               "A simple provenance or full-refresh baseline that is competitive on real, human-annotated data should trigger a revision of the research question.\n")
    return "\n".join(out)


def make_figures(R: Runner):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(R.store.path("figures"), exist_ok=True)
    res = R.results
    if "exp1_baselines" in res:
        fig, ax = plt.subplots(figsize=(6, 4))
        for r in res["exp1_baselines"]:
            ax.errorbar(r["total_tokens"], r["answer_correctness"], yerr=[[r["answer_correctness"] - r["answer_correctness_ci_lo"]], [r["answer_correctness_ci_hi"] - r["answer_correctness"]]], fmt="o", capsize=2)
            ax.annotate(r["method"], (r["total_tokens"], r["answer_correctness"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("tokens per scenario"); ax.set_ylabel("answer correctness"); ax.set_title("Correctness-cost trade-off (Exp 1)")
        fig.tight_layout(); fig.savefig(R.store.path("figures/exp1_tradeoff.png"), dpi=150); plt.close(fig)
    for name, x, ttl in (("exp2_missing_edges", "edge_drop", "Missing-edge robustness"), ("exp3_false_edges", "false_edge", "False-edge robustness")):
        if name not in res: continue
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
        for m in sorted({r["method"] for r in res[name]}):
            rs = sorted([r for r in res[name] if r["method"] == m], key=lambda r: r[x])
            axs[0].plot([r[x] for r in rs], [r["answer_correctness"] for r in rs], marker="o", label=m)
            axs[1].plot([r[x] for r in rs], [r["total_tokens"] for r in rs], marker="o", label=m)
        axs[0].set_ylabel("answer correctness"); axs[1].set_ylabel("tokens / scenario")
        for a in axs: a.set_xlabel(x)
        axs[0].legend(fontsize=7); fig.suptitle(ttl); fig.tight_layout(); fig.savefig(R.store.path(f"figures/{name}.png"), dpi=150); plt.close(fig)
    if "exp4_revision_types" in res:
        ms = ["ProvenanceOnly", "CurrentSelective", "UncertaintyAware", "FullRefresh"]
        types = sorted({r["revision_type"] for r in res["exp4_revision_types"]})
        fig, ax = plt.subplots(figsize=(10, 3.8)); w = 0.2
        for i, m in enumerate(ms):
            vals = [next((r["answer_correctness"] for r in res["exp4_revision_types"] if r["method"] == m and r["revision_type"] == t), 0) for t in types]
            ax.bar([j + i * w for j in range(len(types))], vals, w, label=m)
        ax.set_xticks([j + 1.5 * w for j in range(len(types))]); ax.set_xticklabels(types, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("answer correctness"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(R.store.path("figures/exp4_revision_types.png"), dpi=150); plt.close(fig)
    rs = [r for r in res.get("exp8_uncertainty_policy", []) if r.get("policy") == "risk_score"]
    if rs:
        fig, ax = plt.subplots(figsize=(5, 3.8))
        rs = sorted(rs, key=lambda r: r["total_tokens"])
        ax.plot([r["total_tokens"] for r in rs], [r["stale_answer_rate"] for r in rs], marker="o")
        for r in rs: ax.annotate(str(r["t_val"]), (r["total_tokens"], r["stale_answer_rate"]), fontsize=7)
        ax.set_xlabel("tokens / scenario"); ax.set_ylabel("stale-answer rate"); ax.set_title("Risk-threshold sweep (test split)")
        fig.tight_layout(); fig.savefig(R.store.path("figures/exp8_risk_frontier.png"), dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/scenarios/pilot")
    ap.add_argument("--benchmark", default=None, help="dir with mixed-domain scenarios for Exp 10")
    ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--experiments", default="all", help="comma list of 0..10 or 'all'")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--llm", action="store_true", help="enable Exp 9 with a live model (needs an API key; responses are cached)")
    ap.add_argument("--llm-provider", default="anthropic", choices=["anthropic", "groq", "gemini", "openrouter"],
                    help="key env var: ANTHROPIC_API_KEY | GROQ_API_KEY | GEMINI_API_KEY (or GOOGLE_API_KEY) | OPENROUTER_API_KEY")
    ap.add_argument("--llm-model", default=None, help="model id (default: a free-tier model for groq/gemini/openrouter, claude-haiku for anthropic)")
    ap.add_argument("--llm-base-url", default=None, help="override the provider endpoint (advanced)")
    ap.add_argument("--llm-rpm", type=float, default=None, help="client-side requests/minute throttle (0 = off)")
    ap.add_argument("--llm-subset", type=int, default=20)
    a = ap.parse_args(argv)
    scs = load_scenarios(a.data)
    bench = load_scenarios(a.benchmark) if a.benchmark else None
    llm = None
    if a.llm:
        from ..generation.llm_runtime import InstrumentedClient, LLMError
        from ..generation.openai_compat import make_live_client, ping
        try:
            inner = make_live_client(a.llm_provider, a.llm_model, rpm=a.llm_rpm, base_url=a.llm_base_url)
            ping(inner)                    # fail fast: bad key / no credits / wrong model must not produce a "completed" run
        except LLMError as e:
            sys.exit(f"ERROR: live-LLM preflight failed ({a.llm_provider}): {e}\nNo Exp 9 run was performed.")
        os.makedirs(a.out, exist_ok=True)
        llm = InstrumentedClient(inner, cache_dir=os.path.join(a.out, "llm_cache"), log_path=os.path.join(a.out, "llm_calls.jsonl"),
                                 max_retries=4, backoff_base=2.0, backoff_cap=30.0)
    R = Runner(scs, a.out, a.seeds, bench, llm, a.llm_subset)
    R.store.snapshot_config(vars(a), [a.data] + ([a.benchmark] if a.benchmark else []))
    R.all(None if a.experiments == "all" else a.experiments.split(","))
    print(f"done -> {a.out}/summary.md")


if __name__ == "__main__":
    main()
