"""Scorer v2 (draft): components and verdicts on recorded-answer dicts, with a scripted judge. v1 is
untouched (tests/test_scoring.py covers it)."""

from __future__ import annotations

from rdagent.answer.semantic import SemanticVerdict
from rdagent.evals.schema import EvalCase
from rdagent.evals.scoring import SCORER_VERSION as V1
from rdagent.evals.scoring_v2 import SCORER_VERSION, score_case_v2
from rdagent.ingest import PassageRecord

P = {"sfip#VII.G": PassageRecord("sfip#VII.G", "sfip", "policy", "VII.G", "Requirements in Case of Loss",
                                 "Within 60 days after the loss, send us a proof of loss, unless we extend the "
                                 "time in writing.", "0")}
CASE = EvalCase(id="q1", domain="insurance", question="When is proof of loss due?", category="single_doc",
                gold_answer="Within 60 days after the loss, send us a proof of loss.",
                gold_citations=["sfip#VII.G"], required_facts=["within 60 days"])
NO = EvalCase(id="q2", domain="insurance", question="What is the premium?", category="not_in_corpus",
              answerable=False)


class Judge:
    """Supports a hypothesis when every listed phrase is in the premise; contradicts on 'never'."""
    name = "scripted"

    def __init__(self, phrases=("60 days",)):
        self.phrases = phrases

    def check(self, claim, evidence_texts):
        text = " ".join(evidence_texts).lower()
        if "never" in claim.lower():
            return SemanticVerdict(False, 0.0, "contradicted", detail={"contradiction": 0.99, "max_contradiction": 0.99})
        ok = any(p in claim.lower() for p in self.phrases) and any(p in text for p in self.phrases)
        return SemanticVerdict(ok, 1.0 if ok else 0.0, "supported" if ok else "not_supported",
                               detail={"contradiction": 0.0, "max_contradiction": 0.0})


def rec(answer, citations=("sfip#VII.G",), claims=None, abstained=False, outcome=None):
    return {"answer": answer, "citations": list(citations), "abstained": abstained, "outcome": outcome,
            "claims": claims if claims is not None else [{"text": answer, "citations": list(citations)}]}


def test_versions_are_distinct():
    assert V1 == "v1" and SCORER_VERSION != V1


def test_a_paraphrased_fact_counts_semantically_where_v1_would_fail():
    s = score_case_v2(CASE, rec("Proof of loss is due 60 days after the loss."), P, Judge())
    assert s.correct and s.facts[0]["how"] == "semantic"


def test_a_wrong_number_is_never_covered_semantically():
    s = score_case_v2(CASE, rec("Proof of loss is due 90 days after the loss."), P, Judge(("days",)))
    assert not s.correct and s.facts[0].get("numbers_missing") == ["60"]


def test_a_verbatim_fact_with_a_contradicted_sentence_fails():
    s = score_case_v2(CASE, rec("Send it within 60 days. You never need to send a proof of loss."), P, Judge())
    assert not s.correct and s.contradiction


def test_omitted_conditions_are_reported_without_failing_the_case():
    s = score_case_v2(CASE, rec("Send a proof of loss within 60 days."), P, Judge())
    assert s.correct and s.conditions_omitted == []  # the gold answer's sentence carries no condition
    case = CASE.model_copy(update={"gold_answer": ""})
    s = score_case_v2(case, rec("Send a proof of loss within 60 days."), P, Judge())
    assert s.correct and any("unless" in c for c in s.conditions_omitted)


def test_citations_must_be_gold_or_support_a_claim():
    s = score_case_v2(CASE, rec("Send a proof of loss within 60 days.", citations=(), claims=[]), P, Judge())
    assert not s.correct


def test_decisions():
    assert not score_case_v2(CASE, rec("", abstained=True), P, Judge()).correct
    assert score_case_v2(NO, rec("", abstained=True), P, Judge()).correct
    assert score_case_v2(NO, rec("Which policy?", outcome="clarification_required"), P, Judge()).correct
    assert not score_case_v2(NO, rec("The premium is $5."), P, Judge()).correct
