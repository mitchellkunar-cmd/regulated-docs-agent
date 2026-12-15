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

from rdagent.answer.verify import evidence_text, verify_claim
from rdagent.evals.dataset import normalize
from rdagent.evals.metrics import abstention_correct, citation_scores, recall_at_k, reciprocal_rank
from rdagent.evals.schema import EvalCase
from rdagent.evals.system import Answer

K = 5
# v1 is the strict scorer every reported number so far uses. It is frozen: a different scoring rule
# gets a new version (scorer v2 lives in scoring_v2.py) and never rescores historical runs.
SCORER_VERSION = "v1"


@dataclass(frozen=True)
class CaseScore:
    recall_at_5: float | None  # None when the question has no gold passages
    doc_recall_at_5: float | None
    citation_precision: float
    citation_recall: float
    facts_covered: float | None
    abstention_correct: bool
    answer_correct: bool
    # Added in v0.4: deeper retrieval metrics, error types and claim-level grounding. None where a
    # metric doesn't apply (no gold passages, or an answer without claim-level citations).
    recall_at_1: float | None = None
    recall_at_3: float | None = None
    recall_at_10: float | None = None
    reciprocal_rank: float | None = None
    false_abstention: bool | None = None  # declined a question the documents answer
    false_answer: bool | None = None  # answered a question the documents don't answer
    evidence_doc_coverage: float | None = None  # share of the gold documents the answer cites
    claims: int | None = None
    claims_unsupported: int | None = None  # not supported by the passages they cite (verify.py)
    claims_citing_gold: int | None = None  # citing at least one gold passage

    def to_dict(self) -> dict:
        return asdict(self)


def facts_covered(answer_text: str, facts: list[str]) -> float:
    text = normalize(answer_text)
    return sum(normalize(f) in text for f in facts) / len(facts)


def _claim_scores(case: EvalCase, answer: Answer, passages: dict | None) -> dict:
    """Claim counts, verified against the cited passages' text by the scorer, not the system."""
    if answer.abstained or not answer.claims or passages is None:
        return {}
    gold = {c.key() for c in case.gold_citations}
    unsupported = 0
    for claim in answer.claims:
        texts = [evidence_text(passages[c.passage_id]) for c in claim.citations if c.passage_id in passages]
        unsupported += not verify_claim(claim.text, texts).supported
    return {"claims": len(answer.claims), "claims_unsupported": unsupported,
            "claims_citing_gold": sum(any(c.key() in gold for c in cl.citations) for cl in answer.claims)}


def score_case(case: EvalCase, answer: Answer, passages: dict | None = None) -> CaseScore:
    """passages (passage id -> PassageRecord) lets claims be checked against the text they cite."""
    abst_ok = abstention_correct(case.answerable, answer.abstained)
    precision, recall = citation_scores(answer.citations, case.gold_citations)
    claims = _claim_scores(case, answer, passages)
    if not case.answerable:
        return CaseScore(None, None, precision, recall, None, abst_ok, answer.abstained,
                         false_abstention=None, false_answer=not answer.abstained, **claims)
    coverage = 0.0 if answer.abstained else facts_covered(answer.text, case.required_facts)
    gold_docs = {c.doc_id for c in case.gold_citations}
    gold = case.gold_citations
    return CaseScore(
        recall_at_5=recall_at_k(answer.retrieved, gold, K),
        doc_recall_at_5=recall_at_k(answer.retrieved, gold, K, doc_only=True),
        citation_precision=precision,
        citation_recall=recall,
        facts_covered=coverage,
        abstention_correct=abst_ok,
        answer_correct=(not answer.abstained) and coverage == 1.0 and recall > 0,
        recall_at_1=recall_at_k(answer.retrieved, gold, 1),
        recall_at_3=recall_at_k(answer.retrieved, gold, 3),
        recall_at_10=recall_at_k(answer.retrieved, gold, 10),
        reciprocal_rank=reciprocal_rank(answer.retrieved, gold),
        false_abstention=answer.abstained,
        false_answer=None,
        evidence_doc_coverage=len(gold_docs & {c.doc_id for c in answer.citations}) / len(gold_docs),
        **claims,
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
