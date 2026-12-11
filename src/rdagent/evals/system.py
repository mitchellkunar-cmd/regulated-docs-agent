"""The contract every system under test meets, so the harness can compare them on equal terms."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from rdagent.evals.schema import Citation
from rdagent.evals.trace import Tracer


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Citation]  # what the answer cites
    abstained: bool  # True when the system says the documents don't answer the question
    retrieved: list[Citation] = field(default_factory=list)  # ranked retrieval results, best first


class AnswerSystem(Protocol):
    name: str

    def config(self) -> dict[str, Any]:
        """Everything that affects answers (model, prompt hash, k, thresholds). Recorded with every run."""
        ...

    def answer(self, question: str, tracer: Tracer) -> Answer: ...
