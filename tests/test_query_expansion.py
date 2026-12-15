"""Query rewriting guard, multi-query fusion and selective reranking (rdagent/systems/query_expansion.py).
Model replies are scripted; nothing calls a network."""

from __future__ import annotations

from tests.test_planning import StubHybrid

from rdagent.answer.providers import ScriptedProvider
from rdagent.evals.trace import Tracer
from rdagent.systems.query_expansion import MultiQueryRetrieval, Rewriter, SelectiveRerank, preserves


def test_preserves_flags_lost_references_numbers_negations_and_names():
    q = "Under 21 CFR 211.208, must Acme Labs not ship salvaged drugs within 30 days?"
    assert preserves(q, "Per 21 CFR 211.208, may Acme Labs not distribute salvaged products within 30 days?") == []
    lost = preserves(q, "Can a firm ship salvaged drugs?")
    assert {x.split()[0] for x in lost} == {"reference", "number", "negation", "name"}


def test_original_query_always_first_and_bad_rewrites_dropped(tmp_path):
    reply = {"rewrites": ["alpha rule within 30 days", "alpha rule within thirty days"], "subquestions": []}
    rw = Rewriter(ScriptedProvider([reply], model="claude-haiku-5-5"), "claude-haiku-5-5", tmp_path / "c.jsonl")
    mq = MultiQueryRetrieval(StubHybrid(), rw)
    queries, dropped = mq.queries("What is the alpha rule within 30 days?")
    assert queries[0] == "What is the alpha rule within 30 days?"
    assert queries[1:] == ["alpha rule within 30 days"]
    assert dropped[0]["lost"] == ["number 30"]
    r = mq.retrieval("What is the alpha rule within 30 days?", Tracer("t"))
    assert r.passages


def test_rewrites_are_cached_and_reused_without_a_provider(tmp_path):
    reply = {"rewrites": ["x"], "subquestions": []}
    cache = tmp_path / "c.jsonl"
    Rewriter(ScriptedProvider([reply], model="m"), "m", cache)("Q?")
    assert Rewriter(None, "m", cache)("Q?")["rewrites"] == ["x"]


def test_a_subquestion_may_not_add_a_number(tmp_path):
    reply = {"rewrites": [], "subquestions": ["alpha within 90 days", "beta rule"]}
    rw = Rewriter(ScriptedProvider([reply], model="m"), "m", tmp_path / "c.jsonl")
    queries, dropped = MultiQueryRetrieval(StubHybrid(), rw, use="subquestions").queries("Alpha and beta rules?")
    assert queries == ["Alpha and beta rules?", "beta rule"] and dropped[0]["lost"] == ["added 90"]


class StubPlain(StubHybrid):
    rrf_k = 60

    def __init__(self, top):
        super().__init__()
        self.top = top

    def fused(self, q):
        cited, routed, order, scores = super().fused(q)
        scores = scores.copy()
        scores[order[0]] = self.top
        return cited, routed, order, scores

    def retrieval(self, q, tracer):
        return "hybrid"


class StubRerank:
    def __init__(self):
        self.calls = 0

    def retrieval(self, q, tracer):
        self.calls += 1
        return "reranked"


def test_selective_rerank_fires_only_when_first_stage_rankings_disagree():
    rr = StubRerank()
    assert SelectiveRerank(StubPlain(2.0 / 61), rr).retrieval("q", Tracer("t")) == "hybrid" and rr.calls == 0
    assert SelectiveRerank(StubPlain(1.0 / 61 + 1.0 / 70), rr).retrieval("q", Tracer("t")) == "reranked"
    assert rr.calls == 1
