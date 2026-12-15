"""Multi-document evidence planning (review P4): retrievers that plan which passages the answerer sees.

All three wrap the hybrid retriever and return an ordinary Retrieval, so the grounded answerer's
evidence budget (8 passages) and selection are unchanged; a passage the plan chose gets the top score
so the answerer's score-ratio rule keeps it. Nothing here calls a model.

    per-document     the documents the question names, plus the first `docs` distinct documents of
                     the global ranking; each document's best `per_doc` passages (the hybrid ranking
                     restricted to that document), taken in turn, then the global ranking
    per-requirement  the question is split deterministically into its clauses (the full question is
                     always the first query, so nothing is lost); each query's ranking is computed and
                     the rankings are fused (reciprocal rank); each query's best `per_query` passages
                     are planned
    + follow-up      per-requirement, then one bounded follow-up when the plan is not covered: a named
                     document with no planned passage gets its best passage, and a question asking for a
                     value (duration, rate, amount...) with no planned passage stating one gets the best
                     passage that states one. At most `follow_up_max` passages are added, once.

Source identity is kept: passages keep their ids, documents and sections, and the routed documents
(named in the question) are passed through unchanged. Jurisdiction, version and applicability come
from the passages' documents (rdagent.metadata) and are not altered. Access control is the store's
(row-level security in Postgres); these planners only reorder passages the retriever already returns.
"""

from __future__ import annotations

import re
from typing import Any

from rdagent.answer.requirements import has_value, plan, value_type
from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord
from rdagent.retrieval import Retrieval
from rdagent.systems.structured import RETRIEVED_DEPTH, _results, terms

_CLAUSE = re.compile(r"\?\s+|;\s*|,\s+and\s+|\s+and\s+(?:also\s+)?(?=(?:what|how|when|which|who|whether|is|are|does|do|can|must)\b)"
                     r"|\s+(?:versus|vs\.?|compared\s+(?:to|with))\s+", re.IGNORECASE)


def decompose(question: str, min_terms: int = 2) -> list[str]:
    """The question, then each clause with at least `min_terms` content terms (deterministic)."""
    parts = [p.strip(" ,.?") for p in _CLAUSE.split(question) if p and p.strip(" ,.?")]
    out = [question]
    for p in parts:
        if len(terms(p)) >= min_terms and p.lower() != question.strip(" ?").lower() and p not in out:
            out.append(p)
    return out


class _Planner:
    name = "planned"

    def __init__(self, hybrid, depth: int = RETRIEVED_DEPTH) -> None:
        self.h, self.s, self.depth = hybrid, hybrid.s, depth

    def config(self) -> dict[str, Any]:
        return {"planner": self.name, "base": self.h.config(), **self.options()}

    def options(self) -> dict[str, Any]:
        return {}

    def _ranked(self, question: str) -> tuple[list[str], set[str], list[int], Any]:
        cited, routed, ranked, fused = self.h.fused(question)
        return cited, routed, list(ranked[:200]), fused

    def _assemble(self, planned: list[int], ranked: list[int], scores, cited: list[str]) -> list[tuple[PassageRecord, float]]:
        top = max([float(scores[i]) for i in ranked[:1]] or [1.0])
        out: list[tuple[PassageRecord, float]] = [(self.s.by_id[pid], float("inf")) for pid in cited]
        have = {p.passage_id for p, _ in out}
        for i in planned:
            p = self.s.passages[i]
            if p.passage_id not in have:
                out.append((p, top))
                have.add(p.passage_id)
        for i in ranked:
            if len(out) >= self.depth:
                break
            p = self.s.passages[i]
            if p.passage_id not in have:
                out.append((p, float(scores[i])))
                have.add(p.passage_id)
        return out[: self.depth]

    def _best_in(self, ranked: list[int], doc: str, n: int) -> list[int]:
        return [i for i in ranked if self.s.passages[i].doc_id == doc][:n]


class PerDocumentRetrieval(_Planner):
    name = "per-document"

    def __init__(self, hybrid, docs: int = 3, per_doc: int = 2, **kw: Any) -> None:
        super().__init__(hybrid, **kw)
        self.docs, self.per_doc = docs, per_doc

    def options(self) -> dict[str, Any]:
        return {"docs": self.docs, "per_doc": self.per_doc}

    def retrieval(self, question: str, tracer: Tracer) -> Retrieval:
        with tracer.span("retrieve", strategy=self.name) as span:
            cited, routed, ranked, scores = self._ranked(question)
            docs = sorted(routed)
            for i in ranked:
                d = self.s.passages[i].doc_id
                if d not in docs and len(docs) < max(self.docs, len(routed)):
                    docs.append(d)
            per = {d: self._best_in(ranked, d, self.per_doc) for d in docs}
            planned = [per[d][r] for r in range(self.per_doc) for d in docs if r < len(per[d])]
            out = self._assemble(planned, ranked, scores, cited)
            span.set(documents=docs, routed_documents=sorted(routed), results=_results(out))
        return Retrieval(out, cited, routed, self.s.query_terms(question))


class PerRequirementRetrieval(_Planner):
    name = "per-requirement"

    def __init__(self, hybrid, per_query: int = 2, rrf_k: int = 60, follow_up: bool = False,
                 follow_up_max: int = 2, **kw: Any) -> None:
        super().__init__(hybrid, **kw)
        self.per_query, self.rrf_k, self.follow_up, self.follow_up_max = per_query, rrf_k, follow_up, follow_up_max
        if follow_up:
            self.name = "per-requirement+follow-up"

    def options(self) -> dict[str, Any]:
        return {"per_query": self.per_query, "rrf_k": self.rrf_k, "follow_up": self.follow_up,
                "follow_up_max": self.follow_up_max}

    def retrieval(self, question: str, tracer: Tracer) -> Retrieval:
        with tracer.span("retrieve", strategy=self.name) as span:
            queries = decompose(question)
            cited, routed, rankings = [], set(), []
            for q in queries:
                c, r, ranked, _ = self._ranked(q)
                cited += [x for x in c if x not in cited]
                if q == question:
                    routed = set(r)  # the documents the question itself names
                rankings.append(ranked)
            fused: dict[int, float] = {}
            for ranked in rankings:
                for rank, i in enumerate(ranked):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            order = sorted(fused, key=lambda i: (-fused[i], i))
            planned: list[int] = []
            for ranked in rankings:
                for i in ranked[: self.per_query]:
                    if i not in planned:
                        planned.append(i)
            scores = {i: fused[i] for i in order}
            out = self._assemble(planned, order, _Scores(scores), cited)
            added: list[str] = []
            if self.follow_up:
                out, added = self._follow_up(question, routed, order, out)
            span.set(queries=queries, routed_documents=sorted(routed), follow_up=added, results=_results(out))
        return Retrieval(out, cited, routed, self.s.query_terms(question))

    def _follow_up(self, question: str, routed: set[str], order: list[int],
                   out: list[tuple[PassageRecord, float]]) -> tuple[list[tuple[PassageRecord, float]], list[str]]:
        """One bounded follow-up for unmet plan requirements; replaces the lowest-ranked unplanned results."""
        ev_plan = plan(question, sorted(routed))
        have_docs = {p.doc_id for p, _ in out}
        top = max([s for _, s in out if s != float("inf")] or [1.0])
        extra: list[PassageRecord] = []
        for req in ev_plan.requirements:
            if req.kind == "document" and req.document not in have_docs:
                best = self._best_in(order, req.document, 1)
                extra += [self.s.passages[i] for i in best]
        vt = value_type(question)
        if vt and not any(has_value(p.text, vt) for p, _ in out):
            for i in order:
                if has_value(self.s.passages[i].text, vt) and self.s.passages[i] not in extra:
                    extra.append(self.s.passages[i])
                    break
        extra = [p for p in extra if p.passage_id not in {q.passage_id for q, _ in out}][: self.follow_up_max]
        if not extra:
            return out, []
        keep = len(out) - len(extra) if len(out) + len(extra) > self.depth else len(out)
        return out[:keep] + [(p, top) for p in extra], [p.passage_id for p in extra]


class _Scores(dict):
    """Index -> fused score, readable like an array (scores[i])."""

    def __getitem__(self, i):
        return dict.get(self, i, 0.0)
