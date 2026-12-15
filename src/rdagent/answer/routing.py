"""Selective escalation to a stronger model.

The small model answers first. The answer is regenerated with a stronger model only when observable
signals say the question is hard or the first answer is in trouble, never on the small model's own
confidence alone:

    declined             no claim survived verification, or the small model reported no support
    verification_failed  at least one of the small model's claims was rejected by verification
    unresolved           the second pass left a core requirement unmet
    conflicting          the documents give different answers (second pass or model)
    ambiguous            the question has more than one reading
    multi_doc            the question compares named documents (deterministic plan)
    conditions           the question or a verified claim turns on conditions or exceptions

The escalated answer goes through the same verification and second pass and replaces the first one.
The decision and its reasons are recorded in the trace.
"""

from __future__ import annotations

import re
from typing import Any

from rdagent.answer.requirements import plan
from rdagent.systems.structured import terms

_CONDITION_WORDS = re.compile(r"\b(unless|except|if|provided|only when|subject to|condition|exclusion|exempt)\w*\b",
                              re.IGNORECASE)


class Escalation:
    TRIGGERS = ("declined", "verification_failed", "unresolved", "conflicting", "ambiguous", "multi_doc",
                "conditions")

    def __init__(self, provider, on: list[str]) -> None:
        unknown = set(on) - set(self.TRIGGERS)
        if unknown:
            raise ValueError(f"unknown escalation triggers {sorted(unknown)}; known: {self.TRIGGERS}")
        self.provider, self.on = provider, list(on)

    def config(self) -> dict[str, Any]:
        return {"model": self.provider.model, "on": self.on}

    def reasons(self, question: str, r, data: dict[str, Any], claims, decision, vtrace: dict | None) -> list[str]:
        fired = []
        support = data.get("support")
        if "declined" in self.on and (not claims or support == "unsupported"):
            fired.append("declined")
        rejected = [c for c in (vtrace or {}).get("claims", []) if c.get("status") == "rejected"]
        if "verification_failed" in self.on and rejected:
            fired.append("verification_failed")
        if "unresolved" in self.on and decision is not None and decision.abstain and claims:
            fired.append("unresolved")
        if "conflicting" in self.on and (support == "conflicting" or
                                         (decision is not None and decision.outcome == "conflicting_evidence")):
            fired.append("conflicting")
        if "ambiguous" in self.on and (support == "ambiguous" or
                                       (decision is not None and decision.outcome == "clarification_required")):
            fired.append("ambiguous")
        if "multi_doc" in self.on and plan(question, sorted(r.routed)).required_documents:
            fired.append("multi_doc")
        if "conditions" in self.on and (len(_CONDITION_WORDS.findall(question)) >= 1 or any(
                "condition the claim omits" in s for c in (vtrace or {}).get("claims", []) for s in c.get("signals", []))):
            fired.append("conditions")
        return fired

    def maybe(self, answerer, question: str, r, data: dict[str, Any], evidence, claims, decision, tracer,
              calls: list[int]):
        """Regenerate with the stronger model if a trigger fires; None to keep the first answer."""
        vtrace = None
        for s in reversed(tracer.spans):
            if s.name == "semantic_verify":
                vtrace = s.attributes
                break
        fired = self.reasons(question, r, data, claims, decision, vtrace)
        with tracer.span("escalation", model=self.provider.model) as span:
            span.set(fired=fired)
            tracer.record_usage(span, "none", 0, 0)
        if not fired:
            return None
        small_provider = answerer.provider
        answerer.provider = self.provider
        try:
            again = answerer._call(tracer, answerer.prompt,
                                   answerer.render(question, evidence, set(r.query_terms) or set(terms(question))),
                                   calls)
        finally:
            answerer.provider = small_provider
        if again is None:
            return None
        escalation, answerer.escalation = answerer.escalation, None  # no second escalation
        try:
            out = answerer.finish(question, r, again, evidence, tracer, None, calls)
        finally:
            answerer.escalation = escalation
        from dataclasses import replace

        return replace(out, sufficiency={**(out.sufficiency or {}),
                                         "escalated": {"model": self.provider.model, "reasons": fired}})
