"""Deterministic per-case scoring.

These scores need no model, so they are exactly reproducible. An LLM judge can add a semantic
verdict on top (see judge.py), but the gate is built on these.

answer_correct is strict on purpose. For an answerable question the system must not abstain, must
state every required fact, and must cite at least one gold passage. For an unanswerable question
it must abstain. A right answer with no supporting citation counts as wrong: in a regulated setting
an uncited claim can't be checked, so it can't be used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from rdagent.evals.dataset import normalize
from rdagent.evals.metrics import abstention_correct, citation_scores, recall_at_k
from rdagent.evals.schema import EvalCase
from rdagent.evals.system import Answer

K = 5


@dataclass(frozen=True)
class CaseScore:
    recall_at_5: float | None  # None when the question has no gold passages
    doc_recall_at_5: float | None
    citation_precision: float
    citation_recall: float
    facts_covered: float | None
    abstention_correct: bool
    answer_correct: bool

    def to_dict(self) -> dict:
        return asdict(self)


def facts_covered(answer_text: str, facts: list[str]) -> float:
    text = normalize(answer_text)
    return sum(normalize(f) in text for f in facts) / len(facts)


def score_case(case: EvalCase, answer: Answer) -> CaseScore:
    abst_ok = abstention_correct(case.answerable, answer.abstained)
    precision, recall = citation_scores(answer.citations, case.gold_citations)
    if not case.answerable:
        return CaseScore(None, None, precision, recall, None, abst_ok, answer.abstained)
    coverage = 0.0 if answer.abstained else facts_covered(answer.text, case.required_facts)
    return CaseScore(
        recall_at_5=recall_at_k(answer.retrieved, case.gold_citations, K),
        doc_recall_at_5=recall_at_k(answer.retrieved, case.gold_citations, K, doc_only=True),
        citation_precision=precision,
        citation_recall=recall,
        facts_covered=coverage,
        abstention_correct=abst_ok,
        answer_correct=(not answer.abstained) and coverage == 1.0 and recall > 0,
    )


def error_score(case: EvalCase) -> CaseScore:
    """A case whose system call raised. It counts as wrong; it is never dropped from the denominator."""
    return CaseScore(
        recall_at_5=0.0 if case.answerable else None,
        doc_recall_at_5=0.0 if case.answerable else None,
        citation_precision=0.0,
        citation_recall=0.0,
        facts_covered=0.0 if case.answerable else None,
        abstention_correct=False,
        answer_correct=False,
    )
