"""The storage and vector-search interface both backends implement.

A search is always made on behalf of a `Principal` (tenant and access groups) and returns sections,
not windows: each section scores the best similarity of any of its windows, as in retrieval. Scores
are inner products of L2-normalized vectors (cosine similarity), ordered best first with ties broken
by passage id, so the two backends can be compared result for result.

    NumPy backend (memory.py): exact search, in process, single tenant per process. It applies the
        principal as a filter; it is not a security boundary (whoever runs the process holds all
        the vectors).
    PostgreSQL backend (pg.py): exact or approximate (HNSW) search; tenant and group access enforced
        by row-level security in the database, so a query without filters still sees only what the
        principal may read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Principal:
    tenant: str
    groups: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        for v in (self.tenant, *self.groups):
            if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", v):
                raise ValueError(f"invalid tenant or group name {v!r}")


@dataclass(frozen=True)
class SearchFilter:
    """Metadata conditions applied before ranking (pre-filtering). None means no condition."""

    domains: frozenset[str] | None = None  # a tenant's store can hold several domains' documents
    doc_ids: frozenset[str] | None = None
    doc_types: frozenset[str] | None = None
    jurisdictions: frozenset[str] | None = None
    as_of: date | None = None  # None: current versions; a date: the versions in effect on that date


@dataclass(frozen=True)
class SectionHit:
    passage_id: str
    doc_id: str
    score: float


class VectorStore(Protocol):
    def search(self, principal: Principal, model_key: str, config: str, query: np.ndarray, k: int,
               flt: SearchFilter | None = None, *, exact: bool = True, ef_search: int | None = None,
               candidates: int | None = None) -> list[SectionHit]: ...


def order_hits(hits: list[SectionHit]) -> list[SectionHit]:
    return sorted(hits, key=lambda h: (-h.score, h.passage_id))


def section_path(doc_type: str, section: str) -> list[str]:
    """A section's place in its document's outline: 211.192 -> [211, 211.192]; VII.G.1 -> [VII,
    VII.G, VII.G.1]; anything else is its own root."""
    if re.fullmatch(r"\d+\.\d+", section):
        return [section.split(".")[0], section]
    if re.fullmatch(r"[IVXLC]+(\.[A-Za-z0-9]+)+", section):
        parts = section.split(".")
        return [".".join(parts[: i + 1]) for i in range(len(parts))]
    return [section]
