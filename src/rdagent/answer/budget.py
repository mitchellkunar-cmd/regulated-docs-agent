"""A local spending cap on model calls, with transactional reservations shared across threads and
processes through a small state file.

    provider_from_name("claude-haiku-5-5", spend_cap_usd=2.0)

This is an estimate kept on this machine, not a limit the provider enforces: it bounds what this
code will send, and it is only as accurate as the price table and the token estimate below.

Before each call the cap reserves the call's worst case: the prompt's tokens estimated high (3
characters per token, every input token billed as a 5-minute cache write at 1.25x) plus `max_tokens`
of output (thinking counts toward it). The reservation is held in the state file until it is settled,
so concurrent calls, in threads or in other processes, see each other's reservations: a call is
refused when spent + open reservations + its own worst case would pass the cap (SpendingCapReached),
without contacting the API.

Settling: after a call returns, its reservation is replaced by the cost of the tokens actually used
(cache writes at 1.25x, cache reads at 0.1x the input rate). After a call that fails once it may have
reached the provider (timeout, connection drop, server error), the whole reservation is charged: the
request may have been billed. A reservation left open by a process that died stays counted against
the cap until `settle_stale` charges it. If the state file can't be read or locked, calls are refused
(fail closed).

The state file (default `.cache/spend/<model>.json`, override with RDA_SPEND_FILE) holds totals,
per-model spend, open reservations and the price assumptions used: no prompts, answers or
credentials.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdagent.evals.trace import LOCAL_PREFIX, PRICES_PER_MTOK

CHARS_PER_TOKEN_LOW = 3.0  # English prose runs ~4 characters per token; 3 overestimates tokens
CACHE_WRITE = 1.25
CACHE_READ = 0.10
# Claude Haiku 5.5 bills a prompt over 100K tokens at a higher rate card.
LONG_PROMPT_TOKENS = 100_000
LONG_PROMPT_PRICES: dict[str, tuple[float, float]] = {"claude-haiku-5-5": (0.50, 2.50)}


class SpendingCapReached(RuntimeError):
    """Raised instead of making a call that could take spend past the cap."""


def prices(model: str, prompt_tokens: int) -> tuple[float, float]:
    if model.startswith(LOCAL_PREFIX):
        return 0.0, 0.0
    if prompt_tokens > LONG_PROMPT_TOKENS and model in LONG_PROMPT_PRICES:
        return LONG_PROMPT_PRICES[model]
    if model not in PRICES_PER_MTOK:
        raise KeyError(f"no price for model {model!r}; a cap needs a price")
    return PRICES_PER_MTOK[model]


def worst_case_usd(model: str, prompt_chars: int, max_tokens: int) -> float:
    tokens = int(prompt_chars / CHARS_PER_TOKEN_LOW) + 1
    price_in, price_out = prices(model, tokens)
    return (tokens * price_in * CACHE_WRITE + max_tokens * price_out) / 1e6


def actual_usd(model: str, uncached: int, cache_write: int, cache_read: int, output: int) -> float:
    price_in, price_out = prices(model, uncached + cache_write + cache_read)
    return (uncached * price_in + cache_write * price_in * CACHE_WRITE + cache_read * price_in * CACHE_READ
            + output * price_out) / 1e6


class BudgetUnavailable(SpendingCapReached):
    """The spend state could not be read or locked; the call is refused (fail closed)."""


LOCK_TIMEOUT_S = 10.0
_THREAD_LOCK = threading.Lock()


@dataclass
class SpendingCap:
    cap_usd: float
    path: Path

    @classmethod
    def for_model(cls, model: str, cap_usd: float, path: str | Path | None = None) -> SpendingCap:
        default = Path(os.environ.get("RDA_SPEND_FILE", Path(".cache") / "spend" / f"{model}.json"))
        return cls(float(cap_usd), Path(path) if path else default)

    # -- state and locking ---------------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"spent_usd": 0.0, "calls": 0, "refused": 0, "reservations": {}, "by_model": {}}
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
            float(state["spent_usd"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise BudgetUnavailable(f"spend state {self.path} is unreadable: {exc}") from exc
        state.setdefault("reservations", {})
        state.setdefault("by_model", {})
        return state

    def _save(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({**state, "cap_usd": self.cap_usd, "updated": time.time()}, indent=1),
                       encoding="utf-8")
        tmp.replace(self.path)

    @contextmanager
    def _locked(self):
        """Thread lock plus a lock file (created exclusively) for other processes. A lock that can't be
        taken within LOCK_TIMEOUT_S means the state can't be established: fail closed."""
        lock = self.path.with_suffix(".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with _THREAD_LOCK:
            deadline = time.monotonic() + LOCK_TIMEOUT_S
            while True:
                try:
                    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    break
                except FileExistsError:
                    if time.monotonic() > deadline:
                        raise BudgetUnavailable(f"could not lock {lock}; if no run is active, delete it") from None
                    time.sleep(0.01)
            try:
                os.write(fd, str(os.getpid()).encode())
                yield
            finally:
                os.close(fd)
                os.unlink(lock)

    # -- transactions --------------------------------------------------------------------------

    @staticmethod
    def committed(state: dict[str, Any]) -> float:
        return float(state["spent_usd"]) + sum(r["usd"] for r in state["reservations"].values())

    def reserve(self, worst_usd: float, model: str = "unknown") -> str:
        """Hold worst_usd against the cap; returns the reservation id to settle or release."""
        with self._locked():
            state = self.state()
            if self.committed(state) + worst_usd > self.cap_usd:
                state["refused"] = state.get("refused", 0) + 1
                self._save(state)
                raise SpendingCapReached(
                    f"spending cap ${self.cap_usd:.2f} reached: ${state['spent_usd']:.4f} spent and "
                    f"${self.committed(state) - state['spent_usd']:.4f} reserved; this call could cost up to "
                    f"${worst_usd:.4f}")
            rid = uuid.uuid4().hex
            state["reservations"][rid] = {"usd": round(worst_usd, 6), "model": model, "pid": os.getpid(),
                                          "created": time.time()}
            state.setdefault("prices_per_mtok", {})[model] = list(PRICES_PER_MTOK.get(model, (None, None)))
            self._save(state)
            return rid

    def settle(self, rid: str, usd: float, model: str = "unknown") -> None:
        """Replace a reservation with the actual cost."""
        with self._locked():
            state = self.state()
            state["reservations"].pop(rid, None)
            self._charge(state, usd, model)
            self._save(state)

    def fail(self, rid: str, *, sent: bool, model: str = "unknown") -> None:
        """A call that raised. If it may have reached the provider, charge the full reservation."""
        with self._locked():
            state = self.state()
            held = state["reservations"].pop(rid, {"usd": 0.0})
            if sent:
                self._charge(state, held["usd"], model)
                state["charged_failures"] = state.get("charged_failures", 0) + 1
            self._save(state)

    def settle_stale(self, older_than_s: float = 3600.0) -> int:
        """Charge reservations left open by processes that ended (counted at their full worst case)."""
        with self._locked():
            state = self.state()
            now = time.time()
            stale = [k for k, r in state["reservations"].items() if now - r["created"] > older_than_s]
            for k in stale:
                r = state["reservations"].pop(k)
                self._charge(state, r["usd"], r.get("model", "unknown"))
            self._save(state)
            return len(stale)

    @staticmethod
    def _charge(state: dict[str, Any], usd: float, model: str) -> None:
        state["spent_usd"] = round(float(state["spent_usd"]) + usd, 6)
        state["calls"] = state.get("calls", 0) + 1
        m = state["by_model"].setdefault(model, {"usd": 0.0, "calls": 0})
        m["usd"] = round(m["usd"] + usd, 6)
        m["calls"] += 1

    # -- compatibility -------------------------------------------------------------------------

    def record(self, usd: float, model: str = "unknown") -> None:
        """Charge a cost with no reservation (kept for callers that predate reservations)."""
        with self._locked():
            state = self.state()
            self._charge(state, usd, model)
            self._save(state)

    def spent(self) -> float:
        return float(self.state()["spent_usd"])
