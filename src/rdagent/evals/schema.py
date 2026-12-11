"""Eval case schema.

Every case names the passages that answer it, so retrieval can be scored separately from the
final answer. Cases that the corpus cannot answer carry no gold citations and expect the agent
to say so rather than guess.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class Category(str, Enum):
    SINGLE_DOC = "single_doc"
    MULTI_DOC = "multi_doc"
    TABLE = "table"
    CROSS_REFERENCE = "cross_reference"
    NOT_IN_CORPUS = "not_in_corpus"


class Citation(BaseModel):
    """A passage that supports an answer: a document and a section within it."""

    doc_id: str
    section: str = ""

    def key(self) -> tuple[str, str]:
        return (self.doc_id, self.section)


class EvalCase(BaseModel):
    id: str
    domain: str
    question: str
    category: Category
    answerable: bool = True
    gold_answer: str = ""
    gold_citations: list[Citation] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> EvalCase:
        if self.category is Category.NOT_IN_CORPUS and self.answerable:
            raise ValueError(f"{self.id}: not_in_corpus cases must set answerable=false")
        if self.answerable and not self.gold_citations:
            raise ValueError(f"{self.id}: answerable cases need at least one gold citation")
        if not self.answerable and self.gold_citations:
            raise ValueError(f"{self.id}: unanswerable cases must not have gold citations")
        return self


def load_cases(path: Path) -> list[EvalCase]:
    """Load cases from a JSONL file, rejecting duplicate ids."""
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        case = EvalCase.model_validate(json.loads(line))
        if case.id in seen:
            raise ValueError(f"{path}:{line_no}: duplicate case id {case.id}")
        seen.add(case.id)
        cases.append(case)
    return cases
