"""A system built from a retriever and an answerer, named "<retriever>+<answerer>".

    structured+evidence     structured retrieval, deterministic evidence answerer
    hybrid+evidence         hybrid retrieval, same answerer
    oracle+evidence         the gold passages as evidence: isolates answering from retrieval

The original system names (structured, hybrid, ...) keep their built-in extractive answer, so every
earlier result stays reproducible.
"""

from __future__ import annotations

from typing import Any

from rdagent.evals.dataset import load_eval_set
from rdagent.evals.system import Answer
from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord
from rdagent.retrieval import Retrieval
from rdagent.systems.structured import RETRIEVED_DEPTH, StructuredRetrieval, _results


class Pipeline:
    def __init__(self, name: str, retriever: Any, answerer: Any) -> None:
        self.name, self.retriever, self.answerer = name, retriever, answerer

    def config(self) -> dict[str, Any]:
        return {"retriever": self.retriever.config(), "answerer": self.answerer.config(),
                "model": self.answerer.config().get("model", "none")}

    def answer(self, question: str, tracer: Tracer) -> Answer:
        retrieval = self.retriever.retrieval(question, tracer)
        if getattr(self.answerer, "follow_up", False):
            # Answerers that gather more evidence get a search over the same retriever.
            return self.answerer.answer(question, retrieval, tracer,
                                        search=lambda q: self.retriever.retrieval(q, tracer))
        return self.answerer.answer(question, retrieval, tracer)


class OracleRetrieval:
    """The eval set's gold passages for each question, best first, then the structured system's own
    results as distractors. For questions with no gold passages, just the structured results.

    Only for diagnosis: it reads the answer key, so it measures how well an answerer uses the right
    evidence when retrieval is perfect. It is never a system to report as a result."""

    name = "oracle"

    def __init__(self, structured: StructuredRetrieval, domain: str, distractors: bool = True) -> None:
        self.s = structured
        self.distractors = distractors
        self.gold = {c.question: [g.passage_id for g in c.gold_citations] for c in load_eval_set(domain).cases}

    def config(self) -> dict[str, Any]:
        return {"retriever": "oracle", "distractors": self.distractors, "structured": self.s.config()}

    def retrieval(self, question: str, tracer: Tracer) -> Retrieval:
        base = self.s.retrieval(question, tracer)
        gold = [self.s.by_id[pid] for pid in self.gold.get(question, []) if pid in self.s.by_id]
        with tracer.span("retrieve.oracle", gold=[p.passage_id for p in gold]) as span:
            top = max([s for _, s in base.results if s != float("inf")] or [1.0])
            out: list[tuple[PassageRecord, float]] = [(p, top) for p in gold]
            if self.distractors or not gold:
                out += [(p, s) for p, s in base.results if p.passage_id not in {g.passage_id for g in gold}]
            out = out[:RETRIEVED_DEPTH]
            span.set(results=_results(out))
        return Retrieval(out, base.cited, base.routed, base.query_terms)
