"""Domain configuration. Moving to a new customer's documents means writing one of these files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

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
    # When several documents hold near-identical copies of a passage, the copy to keep if the question
    # names none of them (e.g. the version of a policy form the client actually holds).
    preferred_documents: list[str] = []
    # Plain words people ask with, mapped to the terms the documents use ("smell" -> "organoleptic").
    # A question containing a key phrase has the mapped terms added to its keyword query.
    query_synonyms: dict[str, list[str]] = {}
    # Jurisdictions whose law the documents cover. When set, a question about another U.S. state's law
    # names something the collection doesn't hold. Empty means jurisdiction isn't a scope limit.
    covered_jurisdictions: list[str] = []
    # Words that name a kind of document in this domain ("policy"). A question that names a document of
    # that kind ("our workers' compensation policy") must match a title or alias, or it names a
    # document the collection doesn't hold.
    document_kinds: list[str] = []
    # Document metadata (rdagent/metadata.py): defaults per document type, then per-document values.
    # Keys: jurisdiction, applies_to, version, effective_from, tenant, access_groups.
    metadata_defaults: dict[str, dict[str, Any]] = {}
    document_metadata: dict[str, dict[str, Any]] = {}

    def document_type(self, type_id: str) -> DocumentType:
        for dt in self.document_types:
            if dt.id == type_id:
                return dt
        raise KeyError(f"domain {self.id} has no document type {type_id!r}")


def load_domain(path: Path) -> Domain:
    return Domain.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
