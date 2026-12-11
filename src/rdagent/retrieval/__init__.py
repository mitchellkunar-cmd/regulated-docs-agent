"""Retrieval strategies share one interface so the eval harness can compare them on equal terms."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from rdagent.evals.schema import Citation


@dataclass(frozen=True)
class Passage:
    doc_id: str
    section: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def citation(self) -> Citation:
        return Citation(doc_id=self.doc_id, section=self.section)


class Retriever(Protocol):
    """Planned implementations: vector (embeddings + pgvector), vectorless (structured index the
    agent navigates by document and section) and hybrid (both, merged)."""

    name: str

    def retrieve(self, question: str, k: int) -> list[Passage]: ...
