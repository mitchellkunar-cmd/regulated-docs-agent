"""Scorer v2 (draft, not adopted): semantic scoring beside the frozen v1 scorer.

v1 (scoring.py) stays the reported scorer. It counts a required fact only when it appears verbatim,
so a correct paraphrase fails and a verbatim fact inside a wrong answer passes. v2 scores the same
recorded answer on separate components:

    decision            declined / clarified / answered, against whether the documents answer it
    fact_coverage       each required fact: verbatim (as v1), or semantically: the judge finds the
                        answer entails the gold sentence that carries the fact, and every number in
                        the fact appears in the answer
    claim_entailment    share of the answer's claims the judge finds supported by the passages they cite
    citation_relevance  share of cited passages that are gold or that the judge finds supporting a claim
    citation_authority  whether a cited passage comes from a gold document
    contradiction       an answer sentence the judge finds contradicted by a gold passage (high threshold)
    conditions          gold sentences that carry a condition or exception (unless, except, provided,
                        if) whose condition the answer doesn't mention: reported, not yet a gate

The judge is a claim verifier (rdagent/answer/semantic.py) that must differ from the answerer's
acceptance gate: today the gate is the lexical checker, so the judge is the NLI verifier.

v2 is applied to recorded runs read-only and written to separate files. It never rewrites a
historical score. Before adoption its verdicts must agree with human labels on the calibration
sheet (scripts/scorer_calibration.py, docs/SCORER_V2.md).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from rdagent.answer.semantic import ClaimVerifier
from rdagent.answer.verify import numbers
from rdagent.evals.dataset import normalize
from rdagent.evals.schema import EvalCase

SCORER_VERSION = "v2-draft"
DECLINING = {"insufficient_evidence", "unreliable_extraction"}
NON_DEFINITIVE = DECLINING | {"clarification_required"}
CONTRADICTION_MIN = 0.95
_SENT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z0-9\"(])")
_CONDITION = re.compile(r"\b(unless|except|provided that|provided|if|only if|but not)\b[^.;]*", re.IGNORECASE)


@dataclass
class CaseScoreV2:
    decision: str  # declined | clarified | answered
    correct: bool
    reasons: list[str] = field(default_factory=list)
    facts: list[dict] = field(default_factory=list)
    fact_coverage: float | None = None
    claim_entailment: float | None = None
    citation_relevance: float | None = None
    citation_authority: bool | None = None
    contradiction: str | None = None
    conditions_omitted: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(re.sub(r"\s+", " ", text or "")) if len(s.split()) >= 3]


def fact_context(case: EvalCase, fact: str, passages: dict) -> str:
    """The sentence that carries a required fact: from the gold answer if it has one, else from a
    gold passage, else the fact itself."""
    nf = normalize(fact)
    for s in _sentences(case.gold_answer):
        if nf in normalize(s):
            return s
    for c in case.gold_citations:
        p = passages.get(c.passage_id)
        for s in _sentences(p.text if p else ""):
            if nf in normalize(s):
                return s
    return fact


def _decision(record: dict) -> str:
    outcome = record.get("outcome")
    if record.get("abstained") or outcome in DECLINING:
        return "declined"
    if outcome == "clarification_required":
        return "clarified"
    return "answered"


def score_case_v2(case: EvalCase, record: dict, passages: dict, judge: ClaimVerifier,
                  premise=None) -> CaseScoreV2:
    """record: a case as runner.py writes it to cases.jsonl (answer, claims, citations, abstained,
    outcome). premise(passage_id) -> the text the judge reads for a passage."""
    premise = premise or (lambda pid: f"{passages[pid].title}\n{passages[pid].text}")
    decision = _decision(record)
    if not case.answerable:
        ok = decision != "answered"
        return CaseScoreV2(decision, ok, [] if ok else ["answered a question the documents don't answer"])
    if decision == "declined":
        return CaseScoreV2(decision, False, ["declined a question the documents answer"], fact_coverage=0.0)

    answer = record.get("answer") or ""
    reasons: list[str] = []
    facts, plain = [], normalize(answer)
    answer_numbers = numbers(answer)
    for fact in case.required_facts:
        if normalize(fact) in plain:
            facts.append({"fact": fact, "covered": True, "how": "verbatim"})
            continue
        ctx = fact_context(case, fact, passages)
        missing = sorted(numbers(fact) - answer_numbers)
        v = judge.check(ctx, [answer]) if not missing else None
        covered = bool(v and v.supported)
        facts.append({"fact": fact, "covered": covered, "how": "semantic" if covered else "missing",
                      "context": ctx, "score": v.score if v else 0.0,
                      **({"numbers_missing": missing} if missing else {})})
    coverage = sum(f["covered"] for f in facts) / len(facts) if facts else 1.0
    if coverage < 1.0:
        reasons.append("required facts missing: " + "; ".join(f["fact"] for f in facts if not f["covered"]))

    claims = record.get("claims") or []
    supported_claims, relevant = 0, set()
    for cl in claims:
        texts = [premise(pid) for pid in cl.get("citations", []) if pid in passages]
        v = judge.check(cl["text"], texts) if texts else None
        if v and v.supported:
            supported_claims += 1
            relevant.update(pid for pid in cl.get("citations", []) if pid in passages)
    gold_ids = {c.passage_id for c in case.gold_citations}
    gold_docs = {c.doc_id for c in case.gold_citations}
    cited = list(dict.fromkeys(record.get("citations") or []))
    relevance = (sum(pid in gold_ids or pid in relevant for pid in cited) / len(cited)) if cited else 0.0
    authority = any(pid.partition("#")[0] in gold_docs for pid in cited)
    if not any(pid in gold_ids or pid in relevant for pid in cited):
        reasons.append("no cited passage is gold or supports a claim")

    contradiction = None
    gold_texts = [premise(pid) for pid in gold_ids if pid in passages]
    for s in _sentences(answer):
        if s.startswith("- ") or not gold_texts:
            continue
        v = judge.check(s, gold_texts)
        # contradiction in the window that best supports the sentence (the relevant one), not the
        # maximum over all windows: a small NLI model calls many unrelated same-topic sentences
        # "contradiction" (E18: the maximum flagged 43 of 73 recorded answers, nearly all correct)
        c = v.detail.get("contradiction", 0.0) if v.detail else (1.0 if v.label == "contradicted" else 0.0)
        if c >= CONTRADICTION_MIN and not v.supported:
            contradiction = s
            reasons.append("an answer sentence is contradicted by a gold passage")
            break

    omitted = []
    for f in facts:
        ctx = f.get("context") or fact_context(case, f["fact"], passages)
        for m in _CONDITION.finditer(ctx):
            words = [w for w in re.findall(r"[a-z0-9]+", m.group(0).lower()) if len(w) > 3][:8]
            if words and sum(w in plain for w in words) / len(words) < 0.5:
                omitted.append(m.group(0).strip())

    ok = coverage == 1.0 and not contradiction and any(pid in gold_ids or pid in relevant for pid in cited)
    return CaseScoreV2(decision, ok, reasons, facts, round(coverage, 4),
                       round(supported_claims / len(claims), 4) if claims else None, round(relevance, 4),
                       authority, contradiction, omitted)
