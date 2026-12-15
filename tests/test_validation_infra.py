"""Validation-set infrastructure (rdagent/evals/validation.py). Every case here is a synthetic stub
for the checks; no validation question is written in this repository."""

from __future__ import annotations

import pytest

from rdagent.evals.validation import (
    STRATA,
    bootstrap_ci,
    check_seal,
    intake_problems,
    mcnemar_exact,
    seal,
)


def stub(k: int, outcome: str = "answered", domain: str = "insurance", strata=()):
    return {"id": f"v{k}", "domain": domain, "expected_outcome": outcome, "strata": list(strata)}


def test_intake_rejects_agent_authorship_self_review_and_bad_outcomes():
    cases = [stub(1), stub(2), stub(3, outcome="maybe")]
    prov = {"v1": {"author": "claude", "reviewer": "J. Doe"}, "v2": {"author": "A", "reviewer": "a"}}
    problems = intake_problems(cases, prov)
    assert any("implementation agent" in p for p in problems)
    assert any("reviewer must differ" in p for p in problems)
    assert any("v3: no provenance" in p for p in problems)
    assert any("expected_outcome 'maybe'" in p for p in problems)


def test_intake_enforces_size_declines_and_strata():
    problems = intake_problems([stub(1)], {"v1": {"author": "A", "reviewer": "B"}})
    assert any("at least 300" in p for p in problems)
    assert any("to decline" in p for p in problems)
    assert sum(p.startswith("stratum") for p in problems) == len(STRATA)


def test_seal_detects_a_change(tmp_path):
    f = tmp_path / "set.json"
    f.write_text('[{"id": "v1"}]', encoding="utf-8")
    s = seal(f, [{"id": "v1"}])
    check_seal(f, s)
    f.write_text('[{"id": "v1", "x": 1}]', encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        check_seal(f, s)


def test_bootstrap_keeps_runs_together_and_mcnemar():
    runs = [[True] * 5] * 8 + [[False] * 5] * 2
    mean, lo, hi = bootstrap_ci(runs)
    assert mean == 0.8 and lo <= 0.8 <= hi
    assert mcnemar_exact([True] * 10, [True] * 10)["p_value"] == 1.0
    r = mcnemar_exact([True] * 8 + [False] * 2, [False] * 8 + [True] * 2)
    assert r["only_a"] == 8 and r["only_b"] == 2 and r["p_value"] == pytest.approx(0.109375)
