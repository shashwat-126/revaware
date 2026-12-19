"""Phase 5 - version-aware update engine.

Wraps the research pipeline (Context / ImpactAnalyzer) with production-style safety:
  * revision intake validation (empty / malformed / oversized / conflicting-id versions are rejected, state untouched)
  * per-answer failure isolation: one failing answer never blocks or corrupts the others
  * explicit statuses: valid | unverified | needs_review | abstained - an answer is never 'valid' unless its evidence is
    verified in the current corpus; failures leave the OLD answer in place marked 'unverified', never silently current
  * retention requires evidence validation; a retained answer whose citations no longer hold is escalated
  * previous answers are kept in history (status 'superseded'), never deleted
  * bounded retries with backoff around model-backed steps; idempotent (same version twice = no-op)
  * atomic persistence (single file, temp + os.replace) with in-memory rollback if the save fails
  * one AuditRecord per answer per revision
"""
from __future__ import annotations
import copy, hashlib, json, os, time, types
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional

from ..experiments.context import Context, RunConfig
from ..impact.impact_analysis import ImpactAnalyzer
from ..impact.uncertainty_policy import UncertaintyConfig
from ..ingestion.version_store import Corpus
from ..schemas import AnswerRecord, Citation
from .audit import AuditRecord, dependency_paths, final_status, VALID, UNVERIFIED, NEEDS_REVIEW, ABSTAINED

DEFAULT_CFG = dict(reader_level="robust", graph_level="robust", normalize_queries=True, uncertain_edges=True, verify_edges=True, retrieval="bm25")  # retrieval=bm25 since Phase 1.1
MAX_DOC_BYTES = 5_000_000


class InvalidRevision(ValueError):
    pass


def validate_documents(docs, max_bytes: int = MAX_DOC_BYTES) -> List[str]:
    problems: List[str] = []
    if not isinstance(docs, dict) or not docs:
        return ["no_documents"]
    for k, v in docs.items():
        if not isinstance(k, str) or not k.strip(): problems.append(f"bad_doc_id:{k!r}")
        elif not isinstance(v, str): problems.append(f"not_text:{k}")
        elif not v.strip(): problems.append(f"empty:{k}")
        elif "\x00" in v: problems.append(f"binary_content:{k}")
        elif len(v.encode("utf-8", "ignore")) > max_bytes: problems.append(f"too_large:{k}")
    if not problems and len(Corpus.from_docs("probe", docs)) == 0:
        problems.append("no_chunks")
    return problems


def _hash(docs: Dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(docs, sort_keys=True).encode()).hexdigest()[:16]


def _relabel(rec: AnswerRecord, mp: Dict[str, str]) -> AnswerRecord:
    rec.version_id = mp.get(rec.version_id, rec.version_id)
    rec.last_validated = mp.get(rec.last_validated, rec.last_validated)
    for c in rec.citations: c.version_id = mp.get(c.version_id, c.version_id)
    for h in rec.history: h["version"] = mp.get(h.get("version"), h.get("version"))
    return rec


@dataclass
class RevisionReport:
    from_version: str
    to_version: str
    status: str                       # applied | partial | no_change | rejected | failed
    counts: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    audit: List[AuditRecord] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self); return d


class UpdateEngine:
    def __init__(self, workdir: Optional[str] = None, cfg: Optional[RunConfig] = None, llm=None,
                 uncertainty: Optional[UncertaintyConfig] = None, max_retries: int = 2, backoff_s: float = 0.0,
                 sleep: Callable[[float], None] = time.sleep, store=None, store_key: str = "engine"):
        self.cfg = cfg or RunConfig(**DEFAULT_CFG)
        self.llm, self.analyzer = llm, ImpactAnalyzer(uncertainty or UncertaintyConfig())
        self.max_retries, self.backoff_s, self._sleep = max_retries, backoff_s, sleep
        self.path = os.path.join(workdir, "engine_state.json") if workdir else None
        self.store, self.store_key = store, f"engine:{store_key}"      # Phase 6: optional SQLite (WAL) backend; same save/load contract as the JSON file
        self.versions: Dict[str, Dict[str, str]] = {}
        self.order: List[str] = []
        self.records: Dict[str, AnswerRecord] = {}
        self.processed: Dict[str, str] = {}      # version -> docs hash
        self.audit: List[dict] = []
        self.last_ctx: Optional[Context] = None   # not persisted: the most recent revision's context (graphs, diff, cost) for inspection/UI
        if self.store is not None and self.store.get_session(self.store_key):
            self._load()
        elif self.path and os.path.exists(self.path):
            self._load()

    # ---------------------------------------------------------------- properties
    @property
    def current(self) -> Optional[str]:
        return self.order[-1] if self.order else None

    def status_summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for r in self.records.values(): out[r.validity] = out.get(r.validity, 0) + 1
        return out

    # ---------------------------------------------------------------- persistence (atomic)
    def _snapshot(self):
        return copy.deepcopy((self.versions, self.order, self.records, self.processed, self.audit))

    def _restore(self, snap) -> None:
        self.versions, self.order, self.records, self.processed, self.audit = snap

    def _save(self) -> None:
        if self.store is not None:
            self.store.put_session(self.store_key, dict(versions=self.versions, order=self.order, processed=self.processed, audit=json.loads(json.dumps(self.audit, default=str)),
                                                        answers={q: r.to_dict() for q, r in self.records.items()}))
            return
        if not self.path: return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        blob = dict(versions=self.versions, order=self.order, processed=self.processed, audit=self.audit,
                    answers={q: r.to_dict() for q, r in self.records.items()})
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(blob, fh, indent=1, default=str); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, self.path)                 # atomic on POSIX: readers see the old or the new file, never a mix

    def _load(self) -> None:
        d = self.store.get_session(self.store_key) if self.store is not None else json.load(open(self.path))
        self.versions, self.order, self.processed, self.audit = d["versions"], d["order"], d["processed"], d["audit"]
        for q, a in d["answers"].items():
            a["citations"] = [Citation(**c) for c in a.get("citations", [])]
            self.records[q] = AnswerRecord(**a)

    # ---------------------------------------------------------------- human review loop
    def review_queue(self) -> List[dict]:
        """Answers that are not 'valid' and need a person (or a stronger verifier): status, why, and the latest audit entry."""
        last = {}
        for a in self.audit: last[a["qid"]] = a
        return [dict(qid=q, query=r.query, value=r.value, state=r.state, validity=r.validity,
                     why=(last.get(q, {}).get("validation") or {}).get("why") or last.get(q, {}).get("error"),
                     reasons=last.get(q, {}).get("reasons", []))
                for q, r in self.records.items() if r.validity in (NEEDS_REVIEW, UNVERIFIED)]

    def resolve_review(self, qid: str, accept: bool = True, value: Optional[float] = None, note: str = "") -> AnswerRecord:
        """Record a human decision. accept=True confirms the current answer (optionally overriding its value)."""
        if qid not in self.records: raise KeyError(qid)
        snap = self._snapshot()
        try:
            r = self.records[qid]
            r.history.append(dict(version=r.version_id, state=r.state, value=r.value, status="human_review",
                                  resolved_by="human", note=note, override=value))
            if value is not None:
                r.value, r.state, r.reason = float(value), "value", "human_override"
            r.validity = VALID if accept else NEEDS_REVIEW
            self.audit.append(dict(qid=qid, action_taken="human_resolution", final_status=r.validity, validation=dict(ok=accept, why="human"),
                                   error=None, to_version=self.current, note=note))
            self._save()
        except Exception:
            self._restore(snap); raise
        return r

    # ---------------------------------------------------------------- retries
    def _retry(self, fn: Callable, what: str):
        last = None
        for i in range(self.max_retries + 1):
            try:
                return fn(), i + 1
            except Exception as e:                      # model timeouts, API errors, malformed output
                last = e
                if i < self.max_retries: self._sleep(min(self.backoff_s * (2 ** i), 30.0))
        raise RuntimeError(f"{what} failed after {self.max_retries + 1} attempts: {last!r}") from last

    # ---------------------------------------------------------------- bootstrap / questions
    def _ctx_single(self, docs: Dict[str, str], queries: List[dict]) -> Context:
        ns = types.SimpleNamespace(documents={"v1": docs, "v2": docs}, queries=queries)
        return Context(ns, self.cfg, self.llm)

    def bootstrap(self, version_id: str, docs: Dict[str, str], questions: Dict[str, str]) -> List[AnswerRecord]:
        if self.order: raise InvalidRevision("engine already bootstrapped; use process_revision")
        problems = validate_documents(docs)
        if problems: raise InvalidRevision(f"invalid documents: {problems}")
        snap = self._snapshot()
        try:
            self.versions[version_id], self.order, self.processed[version_id] = dict(docs), [version_id], _hash(docs)
            self._answer_new(questions, version_id)
            self._save()
        except Exception:
            self._restore(snap); raise
        return list(self.records.values())

    def add_questions(self, questions: Dict[str, str]) -> None:
        if not self.order: raise InvalidRevision("bootstrap first")
        dup = [q for q in questions if q in self.records]
        if dup: raise InvalidRevision(f"question ids already exist: {dup}")
        snap = self._snapshot()
        try:
            self._answer_new(questions, self.current); self._save()
        except Exception:
            self._restore(snap); raise

    def _answer_new(self, questions: Dict[str, str], version_id: str) -> None:
        docs = self.versions[version_id]
        ctx = self._ctx_single(docs, [dict(qid=q, text=t) for q, t in questions.items()])
        for qid, a in ctx.initial_answers().items():
            rec = _relabel(a, {"v1": version_id, "v2": version_id})
            st, _ = final_status(rec, ctx.new)
            rec.validity = st
            self.records[qid] = rec

    # ---------------------------------------------------------------- revision processing
    def process_revision(self, new_version_id: str, new_docs: Dict[str, str]) -> RevisionReport:
        old_id = self.current
        if old_id is None: raise InvalidRevision("bootstrap first")
        rep = RevisionReport(old_id, new_version_id, "applied")
        # idempotence / immutability
        if new_version_id in self.processed:
            if self.processed[new_version_id] == _hash(new_docs):
                rep.status = "no_change"; rep.errors.append("version already processed (idempotent no-op)"); return rep
            rep.status = "rejected"; rep.errors.append(f"version {new_version_id} exists with different content (versions are immutable)"); return rep
        if _hash(new_docs) == self.processed.get(old_id):
            rep.status = "no_change"; rep.errors.append("content identical to current version"); return rep
        problems = validate_documents(new_docs)
        if problems:
            rep.status = "rejected"; rep.errors.append(f"invalid documents: {problems}"); return rep   # nothing touched

        old_docs = self.versions[old_id]
        mp = {"v1": old_id, "v2": new_version_id}
        stored = {q: copy.deepcopy(r) for q, r in self.records.items()}
        # ---- build context (extraction, graphs, diff); failure => all answers 'unverified', nothing advances
        try:
            ns = types.SimpleNamespace(documents={"v1": old_docs, "v2": new_docs},
                                       queries=[dict(qid=q, text=r.query) for q, r in stored.items()])
            ctx = Context(ns, self.cfg, self.llm)
            ctx._init_answers = {q: _relabel(copy.deepcopy(r), {old_id: "v1"}) for q, r in stored.items()}
            decisions = self.analyzer.diagnose(ctx.initial_answers(), ctx)
            self.last_ctx = ctx
        except Exception as e:
            return self._fail_all(rep, f"pipeline_failed:{type(e).__name__}:{e}", old_id)

        staged: Dict[str, AnswerRecord] = {}
        for qid, old in ctx.initial_answers().items():
            d = decisions[qid]
            if stored[qid].validity == UNVERIFIED:      # its provenance cannot be trusted: never retain/revalidate it
                d.action, d.impact = "recompute", "affected"; d.reasons = list(d.reasons) + ["previously_unverified"]
            au = AuditRecord(qid, old_id, new_version_id, impact=d.impact, uncertainty_signals=dict(d.signals),
                             action_planned=d.action, reasons=list(d.reasons),
                             previous=dict(state=old.state, value=old.value, validity=stored[qid].validity),
                             detected_changes=dict(chunks=ctx.diff.summary(), changed_keys=sorted(
                                 (set(ctx.gdiff.changed_keys) | set(ctx.gdiff.rule_changed)) & (ctx.old_graph.ancestors(old.key) | ctx.new_graph.ancestors(old.key) | {old.key})) if "|" in old.key else []),
                             dependency_paths=dependency_paths(ctx, old.key))
            try:
                new, taken, attempts = self._apply(ctx, old, d.action)
                st, val = final_status(new, ctx.new)
                if st == VALID and taken == "revalidate_retained" and d.signals.get("uncertain_edge"):
                    # the deterministic judge re-derives from the fact index and cannot see a change that arrived only as an
                    # unresolved possible dependency, so "still the same" is NOT verification -> a human/model must confirm
                    st, val = NEEDS_REVIEW, dict(val, ok=False, why="unresolved_possible_dependency")
                new.validity = st
                au.action_taken, au.validation, au.final_status, au.attempts = taken, val, st, attempts
                au.new = dict(state=new.state, value=new.value)
                staged[qid] = new
            except Exception as e:                      # isolated: keep the old answer, flag it, continue
                keep = copy.deepcopy(stored[qid]); keep.validity = UNVERIFIED
                au.action_taken, au.final_status, au.error = "failed", UNVERIFIED, f"{type(e).__name__}:{e}"
                au.new = dict(state=keep.state, value=keep.value)
                staged[qid] = keep
                rep.errors.append(f"{qid}:{au.error}")
            rep.audit.append(au)

        # ---- commit (all-or-nothing in memory + atomic file replace)
        snap = self._snapshot()
        try:
            for qid, rec in staged.items():
                failed = rec.validity == UNVERIFIED and rec.version_id == old_id
                if not failed:
                    rec = _relabel(rec, mp)
                    prior = self.records[qid]
                    rec.history = prior.history + [dict(version=old_id, state=prior.state, value=prior.value, status="superseded",
                                                        superseded_by=new_version_id)]
                self.records[qid] = rec
            self.versions[new_version_id], self.processed[new_version_id] = dict(new_docs), _hash(new_docs)
            self.order.append(new_version_id)
            self.audit += [a.to_dict() for a in rep.audit]
            self._save()
        except Exception as e:
            self._restore(snap)
            return self._fail_all(rep, f"commit_failed:{type(e).__name__}:{e}", old_id, rollback=True)
        rep.status = "partial" if rep.errors else "applied"
        for a in rep.audit:
            rep.counts[a.action_taken] = rep.counts.get(a.action_taken, 0) + 1
            rep.counts["status:" + a.final_status] = rep.counts.get("status:" + a.final_status, 0) + 1
        return rep

    def _apply(self, ctx: Context, old: AnswerRecord, planned: str):
        """Execute the planned action; retention must pass evidence validation or it escalates."""
        action = planned
        if action == "retain":
            b = ctx.retain(old)
            ok = final_status(b, ctx.new)[1]["ok"] if b.state == "value" else True
            if not ok:
                action = "revalidate"                   # cannot retain an answer whose evidence no longer holds
            else:
                return b, "retain", 1
        if action == "revalidate":
            (ok, b), n = self._retry(lambda: ctx.revalidate(old), "revalidate")
            if ok and final_status(b, ctx.new)[1]["ok"]:
                return b, "revalidate_retained", n
            action = "recompute"
        new, n = self._retry(lambda: ctx.recompute(old), "recompute")
        return new, ("revalidate_recomputed" if planned in ("retain", "revalidate") else "recompute"), n

    def _fail_all(self, rep: RevisionReport, why: str, old_id: str, rollback: bool = False) -> RevisionReport:
        """Cannot verify anything against the new version: flag every answer 'unverified' (kept, never 'valid')."""
        rep.status = "failed"
        rep.errors.append(why)
        for q, r in self.records.items():
            if r.validity != UNVERIFIED:
                r.validity = UNVERIFIED
            rep.audit.append(AuditRecord(q, old_id, rep.to_version, action_taken="none", final_status=UNVERIFIED, error=why,
                                         previous=dict(state=r.state, value=r.value)))
        self.audit += [a.to_dict() for a in rep.audit]
        try: self._save()
        except Exception: rep.errors.append("could_not_persist_failure_state")
        return rep
