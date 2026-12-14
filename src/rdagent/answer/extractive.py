"""A deterministic answerer that chooses its evidence instead of quoting the top two passages.

It replaces three parts of the original extractive answer, each of which the failure analysis showed
losing questions (docs/EXPERIMENTS.md, E0):

- Declining. The original declined when the top passage shared under half the question's words,
  which turned away a third of answerable insurance questions and still answered most unanswerable
  ones. This answerer declines when the question names something the collection doesn't hold
  (references.py), or when retrieval found nothing that matches the question at all.
- Evidence per document. When a question names several documents, it cites the best passage of
  each, so a comparison isn't answered from one side.
- Citations. It cites the sections the question names, then the top passage, then further passages
  only while they score within `extra_ratio` of the top one, up to `max_cite`. That keeps citations
  to what the evidence supports instead of a fixed two.

The answer still quotes passages word for word, so every claim is the source's own text. It's the
model-free baseline that model-backed answerers are compared against.
"""

from __future__ import annotations

from typing import Any

from rdagent.answer.references import ReferenceResolver
from rdagent.evals.schema import Citation
from rdagent.evals.system import Answer, Claim
from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord
from rdagent.retrieval import Retrieval

DECLINE = "The documents in this collection don't answer that."


def cite(p: PassageRecord) -> Citation:
    return Citation(doc_id=p.doc_id, section=p.section)


class EvidenceAnswerer:
    name = "evidence"

    # extra_ratio 0.6 and max_cite 4 were chosen on dev (docs/EXPERIMENTS.md, E1 and E2).
    def __init__(self, resolver: ReferenceResolver, *, extra_ratio: float | None = 0.6, max_cite: int = 4,
                 per_document: bool = True, check_references: bool = True) -> None:
        self.resolver = resolver
        self.extra_ratio, self.max_cite = extra_ratio, max_cite
        self.per_document, self.check_references = per_document, check_references

    def config(self) -> dict[str, Any]:
        return {"answerer": self.name, "extra_ratio": self.extra_ratio, "max_cite": self.max_cite,
                "per_document": self.per_document, "check_references": self.check_references,
                "model": "none"}

    def select(self, r: Retrieval) -> list[PassageRecord]:
        chosen: list[PassageRecord] = []

        def add(p: PassageRecord) -> None:
            if p.passage_id not in {c.passage_id for c in chosen}:
                chosen.append(p)

        by_id = {p.passage_id: p for p in r.passages}
        for pid in r.cited:
            if pid in by_id:
                add(by_id[pid])
        if self.per_document and len(r.routed) > 1:
            for doc in sorted(r.routed):
                best = next((p for p in r.passages if p.doc_id == doc), None)
                if best is not None:
                    add(best)
        ranked = [(p, s) for p, s in r.results if s != float("inf")]
        if ranked:
            add(ranked[0][0])
            top = ranked[0][1]
            if self.extra_ratio is not None and top > 0:
                for p, s in ranked[1:]:
                    if len(chosen) >= self.max_cite:
                        break
                    if s >= self.extra_ratio * top:
                        add(p)
        return chosen[: max(self.max_cite, len(r.cited))]

    def answer(self, question: str, r: Retrieval, tracer: Tracer) -> Answer:
        retrieved = [cite(p) for p in r.passages]
        with tracer.span("generate", strategy=self.name, model="none") as span:
            missing = self.resolver.unresolved(question) if self.check_references else []
            matched = bool(r.cited) or any(s > 0 for _, s in r.results)
            if missing or not matched:
                reason = (f"names {missing[0].reference!r}, which this collection doesn't hold"
                          if missing else "no passage matches the question")
                span.set(abstained=True, reason=reason)
                tracer.record_usage(span, "none", 0, 0)
                return Answer(DECLINE, [], True, retrieved, support="unsupported")
            evidence = self.select(r)
            covered = {p.doc_id for p in evidence}
            partial = self.per_document and len(r.routed) > 1 and not r.routed <= covered
            span.set(abstained=False, cited=[p.passage_id for p in evidence], partial=partial)
            tracer.record_usage(span, "none", 0, 0)
        claims = [Claim(p.text, [cite(p)]) for p in evidence]
        return Answer("\n\n".join(p.text for p in evidence), [cite(p) for p in evidence], False, retrieved,
                      claims, "partial" if partial else "supported")
