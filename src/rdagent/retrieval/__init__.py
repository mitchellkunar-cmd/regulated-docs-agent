"""The retrieval interface every system shares, so answerers can be swapped over any retriever.

A system under test is a retriever plus an answerer. The retriever returns a `Retrieval`: ranked
passages with scores, the sections the question cites directly, and the documents it names. The
answerer turns that into an `Answer`. The original systems keep their built-in extractive answerer
and also expose their retrieval, so new answerers are compared over exactly the same evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord


@dataclass(frozen=True)
class Retrieval:
    results: list[tuple[PassageRecord, float]]  # best first; inf marks a section the question cites
    cited: list[str] = field(default_factory=list)  # passage ids cited directly in the question
    routed: set[str] = field(default_factory=set)  # document ids the question names
    query_terms: list[str] = field(default_factory=list)

    @property
    def passages(self) -> list[PassageRecord]:
        return [p for p, _ in self.results]


class Retriever(Protocol):
    name: str

    def config(self) -> dict: ...

    def retrieval(self, question: str, tracer: Tracer) -> Retrieval: ...
