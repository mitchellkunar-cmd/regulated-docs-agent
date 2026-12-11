"""Eval case schema.

Every case names the passages that answer it, so retrieval can be scored separately from the
final answer. Cases that the corpus cannot answer carry no gold citations and expect the agent
to say so rather than guess.

Each answerable case also lists required facts: short phrases that a correct answer must state.
Every required fact must appear word for word in one of the case's gold passages, which the
dataset check enforces. That keeps the answer key tied to the source text rather than to the
author's memory, and it makes answer scoring deterministic before any LLM judge is involved.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Category(str, Enum):
    SINGLE_DOC = "single_doc"
    MULTI_DOC = "multi_doc"
    TABLE = "table"
    CROSS_REFERENCE = "cross_reference"
    NOT_IN_CORPUS = "not_in_corpus"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Citation(BaseModel):
    """A passage that supports an answer: a document and a section within it."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    section: str = ""

    def key(self) -> tuple[str, str]:
        return (self.doc_id, self.section)

    @property
    def passage_id(self) -> str:
        return f"{self.doc_id}#{self.section}"

    @classmethod
    def parse(cls, passage_id: str) -> Citation:
        doc_id, _, section = passage_id.partition("#")
        return cls(doc_id=doc_id, section=section)


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    domain: str
    question: str
    category: Category
    difficulty: Difficulty = Difficulty.MEDIUM
    answerable: bool = True
    gold_answer: str = ""
    gold_citations: list[Citation] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="before")
    @classmethod
    def _citations_from_ids(cls, data: dict) -> dict:
        # The YAML files write citations as passage ids ("21-cfr-211#211.192") for readability.
        cites = data.get("gold_citations") if isinstance(data, dict) else None
        if cites and all(isinstance(c, str) for c in cites):
            data = {**data, "gold_citations": [Citation.parse(c) for c in cites]}
        return data

    @model_validator(mode="after")
    def _consistent(self) -> EvalCase:
        if self.category is Category.NOT_IN_CORPUS and self.answerable:
            raise ValueError(f"{self.id}: not_in_corpus cases must set answerable=false")
        if self.answerable and not self.gold_citations:
            raise ValueError(f"{self.id}: answerable cases need at least one gold citation")
        if self.answerable and not self.required_facts:
            raise ValueError(f"{self.id}: answerable cases need at least one required fact")
        if not self.answerable and (self.gold_citations or self.required_facts):
            raise ValueError(f"{self.id}: unanswerable cases must not have gold citations or facts")
        if self.category is Category.MULTI_DOC and len({c.doc_id for c in self.gold_citations}) < 2:
            raise ValueError(f"{self.id}: multi_doc cases must cite at least two documents")
        if self.category is Category.CROSS_REFERENCE and len(self.gold_citations) < 2:
            raise ValueError(f"{self.id}: cross_reference cases must cite at least two passages")
        return self


def load_cases(path: Path) -> list[EvalCase]:
    """Load cases from a YAML file (a list under `cases:`), rejecting duplicate ids."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    domain = raw.get("domain")
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for item in raw.get("cases", []):
        case = EvalCase.model_validate({"domain": domain, **item})
        if case.id in seen:
            raise ValueError(f"{path}: duplicate case id {case.id}")
        seen.add(case.id)
        cases.append(case)
    return cases
