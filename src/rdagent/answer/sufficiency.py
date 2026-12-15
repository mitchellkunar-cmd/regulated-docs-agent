"""Evidence sufficiency: decide what the user is told, from the plan, the model's assessment and the
claims that survived verification.

Six outcomes:

| Outcome | Shown to the user | Counts as declining (scorer v1) |
|---|---|---|
| supported | the answer | no |
| supported_with_limitations | the answer, plus what the documents don't establish (secondary parts only) | no |
| insufficient_evidence | "the documents don't establish ...", with what was and wasn't found | yes |
| clarification_required | the question is ambiguous; each reading and its answer, or a request to choose | no |
| conflicting_evidence | the documents disagree; each provision with its source | no |
| unreliable_extraction | the needed text is redacted, garbled or unreadable in the source | yes |

The rule the review asked for: a definitive answer is never returned while a core requirement is
unsupported. Core requirements come from the deterministic plan (requirements.py) and from the
model's own requirement list; the model can add core requirements but not remove the plan's. A core
requirement counts as established only through a claim that passed verification. The model saying
"supported" is not enough.

The policy was written from the outcome definitions above and checked on development cases
(evals/sufficiency/) and replays of dev runs; it was not adjusted on the test split.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rdagent.answer.requirements import REDACTION, EvidencePlan, has_value

SUPPORTED = "supported"
LIMITED = "supported_with_limitations"
INSUFFICIENT = "insufficient_evidence"
CLARIFY = "clarification_required"
CONFLICTING = "conflicting_evidence"
UNRELIABLE = "unreliable_extraction"
OUTCOMES = (SUPPORTED, LIMITED, INSUFFICIENT, CLARIFY, CONFLICTING, UNRELIABLE)
DECLINING = frozenset({INSUFFICIENT, UNRELIABLE})


@dataclass(frozen=True)
class VerifiedClaim:
    """A claim that passed verification: its text, the documents it cites, and the index the model
    gave it (so the model's requirement list can point at it)."""

    text: str
    documents: tuple[str, ...]
    index: int | None = None


@dataclass
class Decision:
    outcome: str
    reasons: list[str] = field(default_factory=list)
    unmet: list[str] = field(default_factory=list)  # core requirements not established

    @property
    def abstain(self) -> bool:
        return self.outcome in DECLINING

    def to_dict(self) -> dict[str, Any]:
        return {"outcome": self.outcome, "abstain": self.abstain, "reasons": self.reasons, "unmet": self.unmet}


def _model_core(model: dict[str, Any] | None) -> list[dict[str, Any]]:
    reqs = (model or {}).get("requirements") or []
    return [r for r in reqs if isinstance(r, dict) and r.get("core")]


def decide(plan: EvidencePlan, model: dict[str, Any] | None, claims: list[VerifiedClaim],
           evidence_texts: list[str]) -> Decision:
    """model: the model's parsed output (support, gaps, and for the v2 schema requirements and
    extraction_issue), or None when replaying a run that didn't record them."""
    support = (model or {}).get("support")
    extraction = str((model or {}).get("extraction_issue") or "").strip()
    redacted = any(REDACTION.search(t) for t in evidence_texts)

    def no_answer(reason: str, unmet: list[str] | None = None) -> Decision:
        if extraction:
            return Decision(UNRELIABLE, [reason, f"source extraction: {extraction}"], unmet or [])
        return Decision(INSUFFICIENT, [reason], unmet or [])

    if support == "unsupported" or not claims:
        return no_answer("no claim survived verification" if claims == [] else "the model found no support")

    unmet: list[str] = []
    kept = {c.index for c in claims if c.index is not None}

    # The model's own core requirements: established only through a verified claim.
    conflicted = False
    for r in _model_core(model):
        status = str(r.get("status", "")).lower()
        name = str(r.get("requirement", "core requirement"))
        linked = {i for i in (r.get("claims") or []) if isinstance(i, int)}
        if status == "conflicting":
            conflicted = True
        elif status != "established":
            unmet.append(f"{name} ({status or 'no status'})")
        elif linked and not linked & kept:
            unmet.append(f"{name} (its claims failed verification)")

    # The plan's value requirement: some verified claim must state a value of that type.
    if plan.value_type and not any(has_value(c.text, plan.value_type) for c in claims):
        unmet.append(f"a {plan.value_type} value")
        if redacted and not extraction:
            extraction = "the value appears redacted in the source ((b)(4) or similar)"

    # The plan's documents: each named document must be cited by a verified claim.
    cited = {d for c in claims for d in c.documents}
    unmet += [f"evidence from {d}" for d in plan.required_documents if d not in cited]

    # An ambiguous question leaves requirements unmet by nature: which reading applies is unknown.
    # When verified claims answer at least one reading, ask which one is meant (showing what each
    # reading's evidence says) rather than decline. Nothing definitive is asserted either way.
    if support == "ambiguous" and not extraction:
        return Decision(CLARIFY, ["the question has more than one reading"]
                        + (["not established until the reading is known: " + "; ".join(unmet)] if unmet else []),
                        unmet)
    if unmet:
        return no_answer("core requirement not established: " + "; ".join(unmet), unmet)
    if support == "conflicting" or conflicted:
        return Decision(CONFLICTING, ["the documents give different answers"])
    if support == "partial":
        return Decision(LIMITED, ["every core requirement is established; secondary parts are not"])
    return Decision(SUPPORTED, [])
