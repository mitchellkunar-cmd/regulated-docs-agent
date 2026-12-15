"""What a question needs before it can be answered: an explicit evidence-requirement plan.

The planner is deterministic and runs before any model call. It reads the question's form, not its
answer, so it can't be fitted to answers:

- The core requirement is always the question's main ask.
- A question asking for a quantity ("how long", "how much", "what rate", "how many", "what date")
  needs a value of that type in the evidence: a duration, an amount, a rate or percentage, a count or
  a date. An answer without one hasn't answered the core question.
- A comparative or multi-document question needs evidence from every document it names, each as a
  core requirement. Documents are the ones the retriever routed the question to (named firms,
  forms, states, CFR parts).
- A named jurisdiction is recorded so the answer can be checked against it.

The model may add requirements of its own (the grounded answerer's schema asks for them, marked
core or secondary), but it can't remove these: the policy in sufficiency.py takes the union.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Question forms that ask for a value, by the value they need. Checked in order; the first match wins.
_VALUE_FORMS: list[tuple[str, re.Pattern]] = [
    ("date", re.compile(r"\b(what|which) date\b|\bon what date\b|\beffective date\b|\bwhen (was|were|did)\b", re.IGNORECASE)),
    ("duration", re.compile(
        r"\bhow long\b|\bhow soon\b|\bwithin how\b|\bhow many (days|weeks|months|years|hours)\b|\bhow much (notice|time)\b"
        r"|\b(time limit|deadline|retention period|expiry period|expiration period)\b", re.IGNORECASE)),
    ("rate", re.compile(r"\b(what|which) (\w+ ){0,3}(rate|percentage|percent|threshold)\b"
                        r"|\b(percentage|percent) (\w+ ){0,2}limit\b|\breject limit\b", re.IGNORECASE)),
    ("count", re.compile(r"\bhow many\b", re.IGNORECASE)),
    # Money: the question names a monetary item.
    ("amount", re.compile(r"\b(what|which|how much) (\w+ ){0,3}(premium|penalty|fine|deductible|sublimit|"
                          r"limit of insurance|price|cost)\b", re.IGNORECASE)),
    # Any other "how much": a quantity of some kind ("twice the quantity", "$1,000", "five days'").
    ("quantity", re.compile(r"\bhow much\b", re.IGNORECASE)),
]
# Explicit comparison across documents. Only then is each routed document a core requirement:
# routing is lexical and also fires on documents a question mentions in passing.
_COMPARATIVE = re.compile(r"\b(compare[sd]?|comparison|each|differ\w*|versus|vs\.?)\b|\bthe same (as|under|in|for)\b",
                          re.IGNORECASE)


@dataclass(frozen=True)
class Requirement:
    id: str
    text: str
    core: bool
    kind: str  # "answer", "value", "document", "jurisdiction"
    value_type: str | None = None  # date, duration, rate, count, amount, quantity
    document: str | None = None


@dataclass
class EvidencePlan:
    question: str
    requirements: list[Requirement] = field(default_factory=list)
    comparative: bool = False

    @property
    def core(self) -> list[Requirement]:
        return [r for r in self.requirements if r.core]

    @property
    def required_documents(self) -> list[str]:
        return [r.document for r in self.requirements if r.kind == "document" and r.document]

    @property
    def value_type(self) -> str | None:
        return next((r.value_type for r in self.requirements if r.kind == "value"), None)

    def to_dict(self) -> dict:
        return {"comparative": self.comparative,
                "requirements": [r.__dict__ for r in self.requirements]}


def value_type(question: str) -> str | None:
    for kind, pattern in _VALUE_FORMS:
        if pattern.search(question):
            return kind
    return None


def plan(question: str, routed_documents: list[str] | tuple[str, ...] = (), jurisdiction: str | None = None) -> EvidencePlan:
    reqs = [Requirement("core", "the question's main ask", True, "answer")]
    vt = value_type(question)
    if vt:
        reqs.append(Requirement("value", f"a {vt} that answers the question", True, "value", value_type=vt))
    docs = sorted(set(routed_documents))
    comparative = len(docs) >= 2 and bool(_COMPARATIVE.search(question))
    if comparative:
        reqs += [Requirement(f"doc:{d}", f"evidence from {d}", True, "document", document=d) for d in docs]
    if jurisdiction:
        reqs.append(Requirement("jurisdiction", f"applies to {jurisdiction}", True, "jurisdiction"))
    return EvidencePlan(question, reqs, comparative)


# -- value detection, used by the policy on verified claims ---------------------------------------

_NUMBER = r"(\d[\d,]*(\.\d+)?|\.\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|" \
          r"thirty|forty|fifty|sixty|ninety|hundred)"
_VALUE_PATTERNS = {
    "duration": re.compile(rf"\b{_NUMBER}[\s-]+(\w+[\s-]+)?(business\s+)?(day|week|month|year|hour|minute)s?\b"
                          r"|\bimmediate(ly)?\b|\bprompt(ly)?\b|without (unnecessary|unreasonable|undue) delay"
                          r"|\bas soon as (possible|practicable)\b|\bforthwith\b", re.IGNORECASE),
    "rate": re.compile(rf"{_NUMBER}\s*(%|percent|per\s*cent)|\$?\.\d+\b|\bper \$?100\b", re.IGNORECASE),
    "amount": re.compile(r"\$\s?\d[\d,]*(\.\d+)?|\b\d[\d,]*\s*(dollars|percent|%)", re.IGNORECASE),
    "count": re.compile(rf"\b{_NUMBER}\b", re.IGNORECASE),
    "quantity": re.compile(rf"\b{_NUMBER}\b|\b(twice|half|double|triple|once)\b|\$\s?\d", re.IGNORECASE),
    "date": re.compile(r"\b(january|february|march|april|may|june|july|august|september|october|november|"
                       r"december)\s+\d{1,2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b(19|20)\d\d-\d\d-\d\d\b", re.IGNORECASE),
}
REDACTION = re.compile(r"\(b\)\(\d\)|\[redacted\]", re.IGNORECASE)


def has_value(text: str, kind: str) -> bool:
    """Whether the text states a value of the kind (a redaction marker is not a value)."""
    return bool(_VALUE_PATTERNS[kind].search(REDACTION.sub(" ", text)))
