"""The eval set as a versioned, verifiable artifact.

`verify` is the gate that keeps the answer key honest. It runs in CI with no network and no model,
and fails when any of these hold:

- a gold citation points at a passage that doesn't exist in the corpus;
- a cited passage's text changed since the case was written (its hash no longer matches the lock);
- a required fact doesn't appear word for word in any of the case's gold passages;
- two cases ask the same question;
- a category falls below its minimum share, so the set can't quietly drift toward easy questions.

The lock file (evals/<domain>.lock.json) pins the SHA-256 of every cited passage. It is regenerated
only on purpose, with `python -m rdagent.evals lock`, after a person has re-read the changed passages.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rdagent.evals.schema import Category, EvalCase, load_cases
from rdagent.ingest import PassageRecord

ROOT = Path(__file__).resolve().parents[3]
EVALS = ROOT / "evals"

# Minimum share of the set for each category, per domain. Unanswerable questions matter most:
# a set without them can't tell a careful agent from one that always answers.
MIN_SHARE = {
    Category.SINGLE_DOC: 0.15,
    Category.MULTI_DOC: 0.10,
    Category.CROSS_REFERENCE: 0.10,
    Category.TABLE: 0.05,
    Category.NOT_IN_CORPUS: 0.12,
}


def normalize(text: str) -> str:
    """Lowercase, straighten quotes and dashes, collapse whitespace: how facts are matched."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("—", "-").replace("–", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass(frozen=True)
class EvalSet:
    domain: str
    path: Path
    cases: list[EvalCase]

    @property
    def sha256(self) -> str:
        """Hash of the parsed cases, so formatting-only edits don't change the version."""
        canon = json.dumps([c.model_dump(mode="json") for c in self.cases], sort_keys=True)
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    def cited_passage_ids(self) -> set[str]:
        return {c.passage_id for case in self.cases for c in case.gold_citations}


def load_eval_set(domain: str, root: Path = EVALS) -> EvalSet:
    path = root / f"{domain}.yaml"
    return EvalSet(domain, path, load_cases(path))


def lock_path(domain: str, root: Path = EVALS) -> Path:
    return root / f"{domain}.lock.json"


def build_lock(eval_set: EvalSet, passages: dict[str, PassageRecord]) -> dict[str, str]:
    missing = sorted(eval_set.cited_passage_ids() - passages.keys())
    if missing:
        raise ValueError(f"cannot lock: unknown passages {missing}")
    return {pid: passages[pid].sha256 for pid in sorted(eval_set.cited_passage_ids())}


def verify(eval_set: EvalSet, passages: dict[str, PassageRecord], lock: dict[str, str]) -> list[str]:
    """Return every problem found; an empty list means the eval set is sound."""
    problems: list[str] = []
    for case in eval_set.cases:
        if case.domain != eval_set.domain:
            problems.append(f"{case.id}: domain {case.domain!r} in the {eval_set.domain} set")
        texts = []
        for cite in case.gold_citations:
            p = passages.get(cite.passage_id)
            if p is None:
                problems.append(f"{case.id}: unknown passage {cite.passage_id}")
                continue
            texts.append(normalize(p.text))
            if lock.get(cite.passage_id) != p.sha256:
                problems.append(f"{case.id}: {cite.passage_id} changed since it was locked; re-read it, then relock")
        for fact in case.required_facts:
            if texts and not any(normalize(fact) in t for t in texts):
                problems.append(f"{case.id}: required fact not found in its gold passages: {fact!r}")

    questions = Counter(normalize(c.question) for c in eval_set.cases)
    problems += [f"duplicate question: {q!r}" for q, n in questions.items() if n > 1]

    n = len(eval_set.cases)
    shares = Counter(c.category for c in eval_set.cases)
    for cat, minimum in MIN_SHARE.items():
        if n and shares[cat] / n < minimum:
            problems.append(f"category {cat.value} is {shares[cat]}/{n}; the minimum share is {minimum:.0%}")

    stale = sorted(set(lock) - eval_set.cited_passage_ids())
    problems += [f"lock lists {pid}, which no case cites; relock" for pid in stale]
    return problems


SPLITS = EVALS / "splits.json"


def assign_splits(eval_set: EvalSet, salt: str = "split-v1") -> dict[str, str]:
    """Half of each category goes to `dev` (used while tuning a system) and half to `test`
    (held out: looked at only to report). Order within a category is by a salted hash of the
    case id, so nobody chooses which questions land where. Odd counts give test the extra case."""
    by_cat: dict[Category, list[EvalCase]] = {}
    for case in eval_set.cases:
        by_cat.setdefault(case.category, []).append(case)
    out = {}
    for cases in by_cat.values():
        ranked = sorted(cases, key=lambda c: hashlib.sha256(f"{salt}:{c.id}".encode()).hexdigest())
        for i, case in enumerate(ranked):
            out[case.id] = "test" if i % 2 == 0 else "dev"
    return out


def assign_new(case_ids: list[str], existing: dict[str, str], salt: str = "split-v1") -> dict[str, str]:
    """Assign only cases that have no split yet, each by its own salted hash, so adding questions never
    moves an existing question between dev and test."""
    return {cid: ("test" if int(hashlib.sha256(f"{salt}:{cid}".encode()).hexdigest(), 16) % 2 == 0 else "dev")
            for cid in case_ids if cid not in existing}


def load_splits(path: Path = SPLITS) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))["assignments"] if path.exists() else {}


def subset(eval_set: EvalSet, split: str, splits: dict[str, str]) -> EvalSet:
    """The cases in one split. `all` returns the whole set."""
    if split == "all":
        return eval_set
    missing = [c.id for c in eval_set.cases if c.id not in splits]
    if missing:
        raise ValueError(f"cases with no split assignment: {missing[:5]}; run `python -m rdagent.evals split --add-new`")
    return EvalSet(eval_set.domain, eval_set.path, [c for c in eval_set.cases if splits[c.id] == split])


def load_lock(domain: str, root: Path = EVALS) -> dict[str, str]:
    path = lock_path(domain, root)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
