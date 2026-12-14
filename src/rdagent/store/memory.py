"""The in-memory (NumPy) backend: exact search over window vectors held in the process.

It is the reference the PostgreSQL backend is checked against, and the default for evaluation and CI:
no server, exact results, bit-for-bit repeatable. It filters by the principal's tenant and groups so
the same calls behave the same on both backends, but it is not an authorization boundary.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from rdagent.ingest import PassageRecord
from rdagent.metadata import DocumentMeta
from rdagent.retrieval.ranking import ranking, tie_ranks
from rdagent.store.base import Principal, SearchFilter, SectionHit


class InMemoryVectorStore:
    def __init__(self, passages: list[PassageRecord], meta: dict[str, DocumentMeta], model_key: str,
                 config: str, vectors: np.ndarray, owner: np.ndarray, domain: str = "") -> None:
        if len(owner) != len(vectors):
            raise ValueError("one owner per window vector")
        self.passages, self.meta, self.domain = passages, meta, domain
        self.model_key, self.config = model_key, config
        self.vectors, self.owner = vectors.astype(np.float32, copy=False), np.asarray(owner)
        self.starts = np.flatnonzero(np.r_[True, self.owner[1:] != self.owner[:-1]])
        if len(self.starts) != len(passages):
            raise ValueError("every passage needs at least one window, in passage order")
        self.tie = tie_ranks([p.passage_id for p in passages])
        self.docs = np.array([p.doc_id for p in passages])
        self.types = np.array([meta[p.doc_id].doc_type if p.doc_id in meta else p.doc_type for p in passages])

    def _mask(self, principal: Principal, flt: SearchFilter | None) -> np.ndarray:
        visible = {d for d, m in self.meta.items()
                   if m.tenant == principal.tenant and principal.groups & set(m.access_groups)}
        mask = np.isin(self.docs, sorted(visible))
        if flt is None:
            return mask
        if flt.domains is not None and self.domain not in flt.domains:
            return np.zeros_like(mask)
        if flt.doc_ids is not None:
            mask &= np.isin(self.docs, sorted(flt.doc_ids))
        if flt.doc_types is not None:
            mask &= np.isin(self.types, sorted(flt.doc_types))
        if flt.jurisdictions is not None:
            ok = {d for d, m in self.meta.items() if m.jurisdiction in flt.jurisdictions}
            mask &= np.isin(self.docs, sorted(ok))
        if flt.as_of is not None:
            on: date = flt.as_of
            ok = {d for d, m in self.meta.items() if m.effective_from is None or date.fromisoformat(m.effective_from) <= on}
            mask &= np.isin(self.docs, sorted(ok))
        return mask

    def section_scores(self, query: np.ndarray) -> np.ndarray:
        sims = self.vectors @ query.astype(np.float32, copy=False)
        return np.maximum.reduceat(sims, self.starts)

    def search(self, principal: Principal, model_key: str, config: str, query: np.ndarray, k: int,
               flt: SearchFilter | None = None, *, exact: bool = True, ef_search: int | None = None,
               candidates: int | None = None) -> list[SectionHit]:
        if (model_key, config) != (self.model_key, self.config):
            raise KeyError(f"this store holds {self.model_key}/{self.config}, not {model_key}/{config}")
        if not exact:
            raise ValueError("the in-memory store only does exact search")
        mask = self._mask(principal, flt)
        rows = np.flatnonzero(mask)
        if not len(rows):
            return []
        scores = self.section_scores(query)[rows]
        top = ranking(scores, self.tie[rows])[:k]
        return [SectionHit(self.passages[rows[i]].passage_id, self.passages[rows[i]].doc_id, float(scores[i]))
                for i in top]
