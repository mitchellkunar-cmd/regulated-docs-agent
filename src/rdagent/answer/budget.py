"""A hard spending cap on model calls, shared across runs through a small state file.

    provider_from_name("claude-haiku-5-5", spend_cap_usd=2.0)

Before each call the cap reserves the call's worst case: the prompt's tokens estimated high (3
characters per token, every input token billed as a 5-minute cache write at 1.25x) plus `max_tokens`
of output (thinking counts toward it). A call whose worst case would take total spend past the cap is
refused with SpendingCapReached, without contacting the API. After the call, the reservation is
replaced by the cost of the tokens actually used, priced with cache writes at 1.25x and cache reads
at 0.1x the input rate. Spend is kept in a JSON file (default `.cache/spend/<model>.json`, override
with RDA_SPEND_FILE), so a cap of $2 holds across every run that uses the same file.

The file holds totals only: no prompts, answers or credentials.
"""

from __future__ import annotations

import json
import os
import time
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


@dataclass
class SpendingCap:
    cap_usd: float
    path: Path

    @classmethod
    def for_model(cls, model: str, cap_usd: float, path: str | Path | None = None) -> SpendingCap:
        default = Path(os.environ.get("RDA_SPEND_FILE", Path(".cache") / "spend" / f"{model}.json"))
        return cls(float(cap_usd), Path(path) if path else default)

    def state(self) -> dict[str, Any]:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {"spent_usd": 0.0, "calls": 0, "refused": 0}

    def _save(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({**state, "cap_usd": self.cap_usd, "updated": time.time()}, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def reserve(self, worst_usd: float) -> None:
        state = self.state()
        if state["spent_usd"] + worst_usd > self.cap_usd:
            state["refused"] = state.get("refused", 0) + 1
            self._save(state)
            raise SpendingCapReached(
                f"spending cap ${self.cap_usd:.2f} reached: ${state['spent_usd']:.4f} spent, this call could cost "
                f"up to ${worst_usd:.4f}")

    def record(self, usd: float) -> None:
        state = self.state()
        state["spent_usd"] = round(state["spent_usd"] + usd, 6)
        state["calls"] = state.get("calls", 0) + 1
        self._save(state)

    def spent(self) -> float:
        return float(self.state()["spent_usd"])
