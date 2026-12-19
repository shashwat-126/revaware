"""Mine candidate scenarios from the git history of a documentation repository.

A candidate = two consecutive revisions of one file in which at least one changed line contains a number.  The tool
produces UNLABELLED items (impact_label = null): questions are drafted (by heuristics or an LLM) and humans must label
them - nothing mined here is gold.  Licence/attribution of the source repo is the user's responsibility (recorded in 'source').
"""
from __future__ import annotations
import difflib, fnmatch, json, random, re, subprocess
from collections import Counter
from typing import List, Optional

from .schema import BENCH_VERSION

NUM = re.compile(r"\d")
_URL = re.compile(r"https?://\S+|\]\([^)]*\)|\{\{[^}]*\}\}|`[^`]*`")      # urls, markdown link targets, templating, inline code
_FRONT = re.compile(r"^\s*(weight|title|linktitle|aliases|categories|description|date|slug|id|type|url)\s*:", re.I)


def numbers_in(lines) -> "Counter":
    """Number tokens in prose lines (URLs, link targets, inline code and front-matter keys removed)."""
    c = Counter()
    for ln in lines:
        if _FRONT.match(ln) or ln.lstrip().startswith(("- /", "<!--")):
            continue
        c.update(re.findall(r"(?<![\w.])\d+(?:[.,]\d+)*(?![\w])", _URL.sub(" ", ln)))
    return c


def prose_words(lines) -> "Counter":
    c = Counter()
    for ln in lines:
        if _FRONT.match(ln) or ln.lstrip().startswith(("- /", "<!--")):
            continue
        c.update(re.findall(r"[a-z0-9]+", _URL.sub(" ", ln).lower()))
    return c


def prose_change(removed, added, min_words: int = 3) -> bool:
    """True iff the prose words differ by at least ``min_words`` (re-wrapping, link, front-matter and whitespace edits do not count)."""
    a, b = prose_words(removed), prose_words(added)
    return sum(((a - b) + (b - a)).values()) >= min_words


def numeric_change(removed, added) -> bool:
    """True iff the multiset of prose numbers differs between the removed and the added lines."""
    return numbers_in(removed) != numbers_in(added)


def _git(repo: str, *args: str) -> str:
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()[:200]}")
    return r.stdout


def _sents(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if NUM.search(s) and 25 <= len(s.strip()) <= 220 and not s.strip().startswith("#")]


def heuristic_questions(text: str, k: int = 4, near: str = "", seed: int = 0) -> List[str]:
    """Template questions about number-bearing sentences.  ``near`` = text of the changed lines: half the questions are drawn
    from sentences that share a number with it, half from the rest (fixed seed), so labels are not biased toward 'affected'."""
    ss = _sents(text)
    if not ss:                                                      # no number-bearing sentence: fall back to any prose sentence
        ss = [x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text) if 30 <= len(x.strip()) <= 220 and not x.strip().startswith(("#", "-", "|", "`", "<", "{"))]
        near_w = set(re.findall(r"[a-z]{4,}", near.lower()))
        ss.sort(key=lambda x: -len(near_w & set(re.findall(r"[a-z]{4,}", x.lower()))))      # most overlap with the changed text first
        return [f"According to the document, what is stated about: \"{' '.join(x.split()[:14])}\"?" for x in ss[:k]]
    hot = [s for s in ss if near and set(re.findall(r"\d+(?:\.\d+)?", s)) & set(re.findall(r"\d+(?:\.\d+)?", near))]
    cold = [s for s in ss if s not in hot]
    random.Random(seed).shuffle(cold)
    pick = hot[: max(k // 2, 1)] + cold[: k - min(len(hot), max(k // 2, 1))] if near else ss[:k]
    return [f"According to the document, what is stated about: \"{' '.join(s.split()[:14])}\"?" for s in pick[:k]]


def llm_questions(client, text: str, k: int = 4, near: str = "") -> List[str]:
    from ..generation.structured_output import parse_json_block
    sysm = "You write factual questions answerable from a document. Output ONLY JSON: {\"questions\": [str, ...]}. Prefer questions whose answer is a number, limit or condition."
    try:
        qs = parse_json_block(client.complete(sysm, f"Write {k} questions answerable from this document:\n\n{text[:6000]}", max_tokens=400).text)["questions"]
        qs = [q.strip() for q in qs if isinstance(q, str) and 10 <= len(q.strip()) <= 240]
        return qs[:k] or heuristic_questions(text, k, near)
    except Exception:
        return heuristic_questions(text, k, near)


def mine_git(repo: str, patterns: List[str], max_pairs: int = 20, min_chars: int = 200, max_chars: int = 12000,
             client=None, n_questions: int = 4, source_name: str = "", require_numeric: bool = True) -> List[dict]:
    files = [f for f in _git(repo, "ls-files").splitlines() if any(fnmatch.fnmatch(f, p) for p in patterns)]
    items = []
    for path in files:
        revs = _git(repo, "log", "--follow", "--format=%H\x1f%cI\x1f%s", "--", path).strip().splitlines()
        revs = [r.split("\x1f") for r in revs if r]
        for (new, ndate, nsub), (old, odate, _) in zip(revs, revs[1:]):          # log is newest first
            try:
                a, b = _git(repo, "show", f"{old}:{path}"), _git(repo, "show", f"{new}:{path}")
            except RuntimeError:
                continue
            if not (min_chars <= len(a) <= max_chars and min_chars <= len(b) <= max_chars) or a.strip() == b.strip():
                continue
            diff = [ln for ln in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0) if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]
            removed, added = [ln[1:] for ln in diff if ln[0] == "-"], [ln[1:] for ln in diff if ln[0] == "+"]
            ok = numeric_change(removed, added) if require_numeric else prose_change(removed, added)
            if not ok:                                              # link, front-matter, re-wrap and whitespace edits are always skipped
                continue
            near = " ".join(removed)
            qs = (llm_questions(client, a, n_questions, near) if client else heuristic_questions(a, n_questions, near))
            if not qs:
                continue
            sid = f"mined_{re.sub(r'[^a-z0-9]+', '_', path.lower()).strip('_')[:40]}_{new[:7]}"
            items.append(dict(bench_version=BENCH_VERSION, scenario_id=sid, domain="mined", split="unassigned",
                              documents=dict(v1={path: a}, v2={path: b}),
                              questions=[dict(qid=f"q{i + 1}", text=t, stored_answer_v1=dict(state="value", value=None, text=None), impact_label=None, labels={},
                                              label_source="unlabelled", new_answer=None) for i, t in enumerate(qs)],
                              provenance=dict(origin="mined", annotators=[], adjudicated=False,
                                              source=dict(repo=source_name or repo, path=path, commit_old=old, commit_new=new, date_old=odate, date_new=ndate,
                                                          commit_subject=nsub, questions_drafted_by="llm" if client else "heuristic"))))
            if len(items) >= max_pairs:
                return items
    return items
