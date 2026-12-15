"""Infrastructure for the independent validation set (docs/VALIDATION_SPEC.md). It holds no questions.

The set is written by qualified people who are not the implementation agent and is stored outside
this repository until a configuration is frozen. This module only:

    intake_problems(cases, provenance)  checks a delivered set against the spec: provenance (author and a
                                        different reviewer per question, neither the agent), outcomes,
                                        stratum minimums, size and decline share
    seal(path)                          records a hash of the delivered file and of each question, so a
                                        later run can prove it used the set as delivered. Only hashes are
                                        written to the repository, never the content.
    check_seal(path, seal)              refuses a set that changed after sealing
    frozen_config_hash(config)          one hash over the frozen system configuration
    bootstrap_ci / mcnemar_exact        the protocol's statistics: question-level bootstrap with each
                                        question's runs kept together, and paired exact McNemar
    paired_bootstrap_diff               the difference between two configurations, resampling questions
    clustered_sign_test                 a paired test with the question, not the run, as the unit
    binomial_interval                   exact (Clopper-Pearson) interval, e.g. for 0 false answers in n

Nothing here generates questions, answers or labels.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

OUTCOMES = ("answered", "answered_with_limits", "clarification_required", "conflicting_sources",
            "insufficient_evidence", "unreliable_source_extraction")
AGENT_AUTHORS = {"agent", "claude", "implementation agent", "ai", "llm"}
# docs/VALIDATION_SPEC.md: minimum per stratum (a question may count toward several)
STRATA = {
    "fda_manufacturing": 150, "insurance": 150, "single_doc_answerable": 60, "multi_doc": 40,
    "ambiguous": 20, "conflicting": 20, "superseded": 15, "missing_evidence": 40, "not_in_documents": 25,
    "negation_exception": 25, "extraction": 15, "adversarial": 15,
}
MIN_TOTAL, MIN_DECLINED = 300, 100


def intake_problems(cases: Sequence[dict[str, Any]], provenance: dict[str, dict[str, str]]) -> list[str]:
    """cases: the delivered questions as dicts with at least id, domain, expected_outcome, strata.
    provenance: id -> {"author", "reviewer", "adjudication"}. Returns every problem; empty = accepted."""
    problems: list[str] = []
    ids = [c.get("id") for c in cases]
    if len(set(ids)) != len(ids):
        problems.append("duplicate question ids")
    counts = dict.fromkeys(STRATA, 0)
    declined = 0
    for c in cases:
        cid = c.get("id", "?")
        p = provenance.get(cid)
        if not p:
            problems.append(f"{cid}: no provenance record")
        else:
            author, reviewer = p.get("author", "").strip().lower(), p.get("reviewer", "").strip().lower()
            if not author or not reviewer:
                problems.append(f"{cid}: author and reviewer are both required")
            elif author == reviewer:
                problems.append(f"{cid}: the reviewer must differ from the author")
            if author in AGENT_AUTHORS or reviewer in AGENT_AUTHORS:
                problems.append(f"{cid}: written or reviewed by the implementation agent")
        outcome = c.get("expected_outcome")
        if outcome not in OUTCOMES:
            problems.append(f"{cid}: expected_outcome {outcome!r} is not one of {OUTCOMES}")
        declined += outcome not in ("answered", "answered_with_limits")
        for s in [c.get("domain"), *c.get("strata", [])]:
            if s in counts:
                counts[s] += 1
    if len(cases) < MIN_TOTAL:
        problems.append(f"{len(cases)} questions; the spec needs at least {MIN_TOTAL}")
    if declined < MIN_DECLINED:
        problems.append(f"{declined} questions to decline; the spec needs at least {MIN_DECLINED}")
    for s, need in STRATA.items():
        if counts[s] < need:
            problems.append(f"stratum {s}: {counts[s]} of at least {need}")
    return problems


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def seal(path: Path, cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Hashes only: of the file, and of each question's canonical JSON."""
    return {"file_sha256": _sha(path.read_bytes()), "questions": len(cases),
            "question_sha256": {c["id"]: _sha(json.dumps(c, sort_keys=True).encode()) for c in cases}}


def check_seal(path: Path, sealed: dict[str, Any]) -> None:
    if _sha(path.read_bytes()) != sealed["file_sha256"]:
        raise ValueError("the validation set changed after it was sealed")


def frozen_config_hash(config: dict[str, Any]) -> str:
    return _sha(json.dumps(config, sort_keys=True, default=str).encode())


def bootstrap_ci(per_question_runs: Sequence[Sequence[bool]], n_boot: int = 2000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float, float]:
    """Mean over runs and questions, with a bootstrap interval that resamples questions and keeps each
    question's runs together (repeated runs are not more questions)."""
    q = [sum(r) / len(r) for r in per_question_runs if r]
    if not q:
        raise ValueError("no observations")
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(q) for _ in q) / len(q) for _ in range(n_boot))
    lo = means[int((1 - level) / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 + level) / 2 * n_boot))]
    return round(sum(q) / len(q), 4), round(lo, 4), round(hi, 4)


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    """Paired exact McNemar on per-question outcomes (e.g. majority-correct) of two configurations."""
    if len(a) != len(b):
        raise ValueError("paired outcomes differ in length")
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n = only_a + only_b
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p_value": 1.0}
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"only_a": only_a, "only_b": only_b, "p_value": round(p, 6)}


def paired_bootstrap_diff(a_runs: Sequence[Sequence[bool]], b_runs: Sequence[Sequence[bool]],
                          n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict[str, float]:
    """Mean of (B - A) per question, with a bootstrap interval over questions. Each list holds, per
    question, that configuration's outcomes across runs; the question is the resampled unit, so
    repeats of one question are never counted as independent evidence."""
    if len(a_runs) != len(b_runs):
        raise ValueError("paired configurations must cover the same questions")
    d = [sum(b) / len(b) - sum(a) / len(a) for a, b in zip(a_runs, b_runs, strict=True) if a and b]
    if not d:
        raise ValueError("no observations")
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n_boot))
    return {"mean_diff": round(sum(d) / len(d), 4), "lo": round(means[int((1 - level) / 2 * n_boot)], 4),
            "hi": round(means[min(n_boot - 1, int((1 + level) / 2 * n_boot))], 4), "questions": len(d)}


def clustered_sign_test(a_runs: Sequence[Sequence[bool]], b_runs: Sequence[Sequence[bool]]) -> dict[str, Any]:
    """Two-sided exact sign test over questions: a question counts once, as better under B, better
    under A, or tied, by its total correct across paired runs. This is the conservative alternative
    to a McNemar test pooled over repeats, which treats correlated repeats as independent pairs."""
    if len(a_runs) != len(b_runs):
        raise ValueError("paired configurations must cover the same questions")
    better_b = sum(sum(b) > sum(a) for a, b in zip(a_runs, b_runs, strict=True))
    better_a = sum(sum(a) > sum(b) for a, b in zip(a_runs, b_runs, strict=True))
    n = better_a + better_b
    if n == 0:
        return {"better_a": 0, "better_b": 0, "ties": len(a_runs), "p_value": 1.0}
    k = min(better_a, better_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"better_a": better_a, "better_b": better_b, "ties": len(a_runs) - n, "p_value": round(p, 6)}


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def binomial_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson interval for k events in n trials. With k = 0 the upper bound
    is 1 - ((1 - level) / 2) ** (1 / n): observing no false answers never shows a zero rate."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n > 0")
    alpha = (1 - level) / 2

    def solve(target: float, kk: int) -> float:  # p with P(X <= kk; n, p) = target (decreasing in p)
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if _binom_cdf(kk, n, mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(1 - alpha, k - 1)
    upper = 1.0 if k == n else solve(alpha, k)
    return round(lower, 4), round(upper, 4)

