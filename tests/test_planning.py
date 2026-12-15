"""Evidence-planning retrievers (rdagent/systems/planning.py) on a stub hybrid retriever. No models."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord
from rdagent.systems.planning import PerDocumentRetrieval, PerRequirementRetrieval, decompose


def rec(doc: str, sec: str, text: str) -> PassageRecord:
    return PassageRecord(passage_id=f"{doc}#{sec}", doc_id=doc, doc_type="form", title=sec, section=sec, text=text,
                         sha256="x")


PASSAGES = [rec("a", "1", "alpha general rule"), rec("a", "2", "alpha more"), rec("a", "3", "alpha other"),
            rec("b", "1", "beta rule applies within 30 days"), rec("c", "1", "gamma text")]


class StubStructured:
    passages = PASSAGES
    by_id: ClassVar[dict] = {p.passage_id: p for p in PASSAGES}

    def query_terms(self, q):
        return q.lower().split()

    def select(self, ranked, scores, cited, routed, depth):
        out = [(self.by_id[c], float("inf")) for c in cited]
        out += [(self.passages[i], float(scores[i])) for i in ranked if self.passages[i].passage_id not in cited]
        return out[:depth]


class StubHybrid:
    """Ranks document a first for every query, b second, c last; routes 'beta' to b."""

    def __init__(self):
        self.s = StubStructured()
        self.queries = []

    def config(self):
        return {"stub": True}

    def fused(self, q):
        self.queries.append(q)
        order = [0, 1, 2, 4, 3]
        scores = np.array([1.0, 0.9, 0.8, 0.1, 0.2])
        routed = {d for d, w in (("a", "alpha"), ("b", "beta")) if w in q.lower()}
        return [], routed, order, scores


def ids(r):
    return [p.passage_id for p in r.passages]


def test_decompose_keeps_the_full_question_first():
    q = "What does the alpha form require, and what does the beta form require?"
    parts = decompose(q)
    assert parts[0] == q and len(parts) == 3


def test_per_document_gives_each_named_document_its_best_passages():
    r = PerDocumentRetrieval(StubHybrid(), docs=2, per_doc=1).retrieval("Compare alpha and beta", Tracer("t"))
    assert ids(r)[:2] == ["a#1", "b#1"]
    assert r.routed == {"a", "b"}


def test_per_requirement_follow_up_adds_a_missing_named_document_once():
    h = StubHybrid()
    r = PerRequirementRetrieval(h, per_query=1, follow_up=True, depth=3).retrieval(
        "How does alpha differ from beta and gamma?", Tracer("t"))
    assert "b#1" in ids(r) and len(ids(r)) == 3
