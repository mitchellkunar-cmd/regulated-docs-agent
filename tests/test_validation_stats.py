"""Phase 5: question-clustered statistics for paired validation (rdagent.evals.validation)."""

from __future__ import annotations

import pytest

from rdagent.evals.validation import binomial_interval, clustered_sign_test, paired_bootstrap_diff


def test_zero_events_never_give_a_zero_upper_bound():
    assert binomial_interval(0, 60) == (0.0, 0.0596)
    assert binomial_interval(0, 15) == (0.0, 0.218)
    lo, hi = binomial_interval(2, 45)
    assert 0 < lo < 2 / 45 < hi < 1


def test_binomial_interval_rejects_impossible_counts():
    with pytest.raises(ValueError):
        binomial_interval(3, 2)


def test_a_question_fixed_in_every_repeat_counts_once_in_the_sign_test():
    # question 0 is fixed in all three repeats; question 1 is broken once
    a = [[False, False, False], [True, True, True], [True, True, True]]
    b = [[True, True, True], [True, True, False], [True, True, True]]
    r = clustered_sign_test(a, b)
    assert (r["better_b"], r["better_a"], r["ties"]) == (1, 1, 1) and r["p_value"] == 1.0


def test_paired_bootstrap_difference_is_centered_on_the_observed_difference():
    a = [[True, True]] * 8 + [[False, False]] * 2
    b = [[True, True]] * 9 + [[False, False]] * 1
    r = paired_bootstrap_diff(a, b, n_boot=500)
    assert r["mean_diff"] == 0.1 and r["lo"] <= 0.1 <= r["hi"] and r["questions"] == 10


def test_unpaired_lengths_are_refused():
    with pytest.raises(ValueError):
        clustered_sign_test([[True]], [[True], [False]])
