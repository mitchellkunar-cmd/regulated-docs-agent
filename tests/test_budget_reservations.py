"""Transactional spending reservations (rdagent/answer/budget.py): concurrency, failures, stale
reservations and fail-closed behavior. No network."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from rdagent.answer import budget
from rdagent.answer.budget import BudgetUnavailable, SpendingCap, SpendingCapReached
from rdagent.answer.providers import CappedProvider, Completion, ModelError, ModelTimeout


def test_open_reservations_count_against_the_cap(tmp_path):
    cap = SpendingCap(1.0, tmp_path / "s.json")
    a = cap.reserve(0.6, "m")
    with pytest.raises(SpendingCapReached):
        cap.reserve(0.5, "m")  # 0.6 held + 0.5 > 1.0, though nothing is spent yet
    cap.settle(a, 0.1, "m")
    cap.reserve(0.5, "m")  # now 0.1 spent + 0.5 held
    st = cap.state()
    assert st["spent_usd"] == pytest.approx(0.1) and len(st["reservations"]) == 1
    assert st["by_model"]["m"]["calls"] == 1 and "m" in st["prices_per_mtok"]


def test_concurrent_reservations_never_commit_past_the_cap(tmp_path):
    cap = SpendingCap(1.0, tmp_path / "s.json")
    granted, peak = [], [0.0]
    guard = threading.Lock()

    def worker(_):
        try:
            rid = SpendingCap(1.0, tmp_path / "s.json").reserve(0.15, "m")
        except SpendingCapReached:
            return
        with guard:
            granted.append(rid)
            peak[0] = max(peak[0], SpendingCap.committed(cap.state()))
        time.sleep(0.01)
        SpendingCap(1.0, tmp_path / "s.json").settle(rid, 0.15, "m")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(worker, range(40)))
    assert len(granted) == 6  # 6 x 0.15 = 0.90; a 7th would pass 1.0
    assert peak[0] <= 1.0 and cap.state()["spent_usd"] == pytest.approx(0.9)
    assert cap.state()["reservations"] == {}


def test_a_failed_call_that_may_have_been_sent_is_charged_in_full(tmp_path):
    class Boom:
        model = "claude-haiku-5-5"

        def config(self):
            return {}

        def complete(self, *a):
            raise ModelTimeout("timed out")

    capped = CappedProvider(Boom(), SpendingCap(1.0, tmp_path / "s.json"))
    with pytest.raises(ModelTimeout):
        capped.complete("s", "u" * 3000, {}, 1000)
    st = SpendingCap(1.0, tmp_path / "s.json").state()
    assert st["reservations"] == {} and st["spent_usd"] > 0 and st["charged_failures"] == 1


def test_a_successful_call_is_settled_at_actual_cost(tmp_path):
    class Ok:
        model = "claude-haiku-5-5"

        def config(self):
            return {}

        def complete(self, *a):
            return Completion("{}", 1000, 100, self.model)

    cap = SpendingCap(1.0, tmp_path / "s.json")
    CappedProvider(Ok(), cap).complete("s", "u", {}, 16000)
    assert cap.state()["reservations"] == {}
    assert cap.spent() == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1e6)


def test_model_errors_are_charged_and_not_swallowed(tmp_path):
    class Refuses:
        model = "claude-haiku-5-5"

        def config(self):
            return {}

        def complete(self, *a):
            raise ModelError("the model declined the request")

    cap = SpendingCap(1.0, tmp_path / "s.json")
    with pytest.raises(ModelError):
        CappedProvider(Refuses(), cap).complete("s", "u", {}, 100)
    assert cap.spent() > 0


def test_reservations_left_by_a_dead_process_count_until_charged(tmp_path):
    cap = SpendingCap(1.0, tmp_path / "s.json")
    cap.reserve(0.4, "m")
    state = cap.state()
    for r in state["reservations"].values():
        r["created"] -= 7200
    (tmp_path / "s.json").write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(SpendingCapReached):
        cap.reserve(0.7, "m")
    assert cap.settle_stale(3600) == 1
    assert cap.spent() == pytest.approx(0.4) and cap.state()["reservations"] == {}


def test_an_unreadable_state_file_fails_closed(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(BudgetUnavailable):
        SpendingCap(1.0, p).reserve(0.01, "m")


def test_a_held_lock_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, "LOCK_TIMEOUT_S", 0.05)
    p = tmp_path / "s.json"
    p.with_suffix(".lock").write_text("123", encoding="utf-8")
    with pytest.raises(BudgetUnavailable):
        SpendingCap(1.0, p).reserve(0.01, "m")


def test_old_state_files_without_reservations_still_load(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"spent_usd": 0.42, "calls": 3, "refused": 0, "cap_usd": 0.5}), encoding="utf-8")
    cap = SpendingCap(0.5, p)
    rid = cap.reserve(0.05, "m")
    cap.settle(rid, 0.01, "m")
    assert cap.spent() == pytest.approx(0.43)
