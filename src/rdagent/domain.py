"""Domain configuration. Moving to a new customer's documents means writing one of these files."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, field_validator


class DocumentType(BaseModel):
    id: str
    description: str
    section_pattern: str

    @field_validator("section_pattern")
    @classmethod
    def _compiles(cls, v: str) -> str:
        re.compile(v, re.MULTILINE)
        return v


class Domain(BaseModel):
    id: str
    name: str
    engagement: str
    document_types: list[DocumentType]
    citation_format: str = "{doc_id} {section}"
    abstain_message: str
    # How people refer to documents by name ("the flood policy"), for retrieval routing.
    document_aliases: dict[str, list[str]] = {}

    def document_type(self, type_id: str) -> DocumentType:
        for dt in self.document_types:
            if dt.id == type_id:
                return dt
        raise KeyError(f"domain {self.id} has no document type {type_id!r}")


def load_domain(path: Path) -> Domain:
    return Domain.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
