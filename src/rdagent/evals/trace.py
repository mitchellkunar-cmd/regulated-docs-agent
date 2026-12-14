"""Per-question traces.

Every question an eval run asks produces one trace: a tree of spans (retrieve, generate, judge)
with timings, inputs and outputs, token counts and cost. Field names follow the OpenTelemetry span
model (trace_id, span_id, parent_span_id, start/end in nanoseconds, attributes, events), so traces
can be shipped to any OTel backend later without reshaping them.

A failed case can be read top to bottom: which passages were retrieved and with what scores, what
prompt the model saw, what it answered, and where the time and money went.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

# USD per million tokens (input, output), Anthropic first-party rates as of November 2026. The run
# manifest records this table, so a later price change doesn't silently rewrite old results.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "none": (0.0, 0.0),
}
LOCAL_PREFIX = "local/"  # models served on this machine (e.g. through Ollama): no per-token cost
STAGES = ("retrieve", "generate", "verify")  # spans timed separately in each question's totals


def _id(n: int) -> str:
    return uuid.uuid4().hex[:n]


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_ns: int
    end_ns: int | None = None
    status: str = "ok"
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    # Wall-clock start for the record; durations come from the monotonic high-resolution timer,
    # because the wall clock is too coarse on some platforms to time millisecond spans.
    _perf_start: int = field(default_factory=time.perf_counter_ns, repr=False)

    def finish(self) -> None:
        self.end_ns = self.start_ns + (time.perf_counter_ns() - self._perf_start)

    def set(self, **attrs: Any) -> None:
        self.attributes.update(attrs)

    def event(self, name: str, **attrs: Any) -> None:
        self.events.append({"name": name, "time_ns": time.time_ns(), "attributes": attrs})

    @property
    def duration_s(self) -> float:
        end = self.end_ns if self.end_ns is not None else self.start_ns + time.perf_counter_ns() - self._perf_start
        return (end - self.start_ns) / 1e9


class Tracer:
    """Collects the spans for one question."""

    def __init__(self, case_id: str) -> None:
        self.trace_id = _id(32)
        self.case_id = case_id
        self.spans: list[Span] = []
        self._stack: list[Span] = []

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        parent = self._stack[-1].span_id if self._stack else None
        s = Span(self.trace_id, _id(16), parent, name, time.time_ns(), attributes=dict(attrs))
        self.spans.append(s)
        self._stack.append(s)
        try:
            yield s
        except Exception as exc:
            s.status = "error"
            s.event("exception", type=type(exc).__name__, message=str(exc))
            raise
        finally:
            s.finish()
            self._stack.pop()

    def record_usage(self, span: Span, model: str, input_tokens: int, output_tokens: int) -> None:
        """Record one model call (or, with model "none", that a step used no model). Local models are
        named "local/<name>" and cost nothing; any other model must have a listed price."""
        if model.startswith(LOCAL_PREFIX):
            price_in, price_out = 0.0, 0.0
        elif model in PRICES_PER_MTOK:
            price_in, price_out = PRICES_PER_MTOK[model]
        else:
            raise KeyError(f"no price for model {model!r}; add it to PRICES_PER_MTOK so cost isn't guessed")
        span.set(
            model_call=model != "none",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=round((input_tokens * price_in + output_tokens * price_out) / 1e6, 6),
        )

    def totals(self) -> dict[str, float]:
        root = next((s for s in self.spans if s.parent_span_id is None), None)
        stage_s = {f"{name}_s": round(sum(s.duration_s for s in self.spans if s.name == name), 6)
                   for name in STAGES}
        return {
            "latency_s": root.duration_s if root else 0.0,
            **stage_s,
            "model_calls": sum(bool(s.attributes.get("model_call")) for s in self.spans),
            "timeouts": sum(any(e["name"] == "exception" and "Timeout" in e["attributes"].get("type", "")
                                for e in s.events) for s in self.spans),
            "input_tokens": sum(s.attributes.get("input_tokens", 0) for s in self.spans),
            "output_tokens": sum(s.attributes.get("output_tokens", 0) for s in self.spans),
            "cost_usd": round(sum(s.attributes.get("cost_usd", 0.0) for s in self.spans), 6),
        }

    def to_dict(self) -> dict[str, Any]:
        spans = [{k: v for k, v in asdict(s).items() if not k.startswith("_")} for s in self.spans]
        return {"trace_id": self.trace_id, "case_id": self.case_id, "spans": spans}
