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
