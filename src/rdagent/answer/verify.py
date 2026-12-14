"""Deterministic claim verification: is a claim supported by the passages it cites?

A claim is supported when
  1. every number it states (digits or number words: "twenty-four", "60") appears in the cited text,
  2. every quoted span ("...") appears word for word in the cited text, and
  3. at least `min_coverage` of its content words (stemmed, stopwords removed) appear in the cited text:
     0.75 for a bare statement, 0.5 when it carries a quoted span that was found verbatim (the quote
     already pins the claim to the text; the statement around it is a paraphrase).

Callers pass each cited passage as "title\ntext", so a claim may name the document it rests on.

This is a lexical check, not entailment: it catches invented numbers, deadlines, amounts and quotes,
and claims about things the cited passage doesn't mention, which are the failures that matter most in
regulatory answers. It can't catch a claim that reuses the passage's words to say something the
passage doesn't (a negation flipped, for example). The scorer uses it independently of the system
under test, and the grounded answerer uses the same check to drop claims before answering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rdagent.systems.structured import terms


def _words(text: str) -> list[str]:
    return text.split()


_UNITS = {w: i for i, w in enumerate(_words(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen"))}
_TENS = {w: 10 * i for i, w in enumerate(_words("_ _ twenty thirty forty fifty sixty seventy eighty ninety"))
         if w != "_"}
_TENS_RE, _UNITS_RE = "|".join(_TENS), "|".join(_UNITS)
_NUMBER_WORD = re.compile(rf"\b(?:({_TENS_RE})(?:[\s-]({_UNITS_RE}))?|({_UNITS_RE})|(hundred|thousand))\b")
_DIGITS = re.compile(r"\d[\d,]*(?:\.\d+)?")
_QUOTE = re.compile(r"[\"“]([^\"”]{8,})[\"”]")
MIN_COVERAGE = 0.75
QUOTED_MIN_COVERAGE = 0.5


def _words_to_digits(text: str) -> str:
    def sub(m: re.Match) -> str:
        if m.group(1):
            return str(_TENS[m.group(1)] + (_UNITS[m.group(2)] if m.group(2) else 0))
        if m.group(3):
            return str(_UNITS[m.group(3)])
        return m.group(4)  # "hundred"/"thousand" stay words; "1,000" is matched as digits
    return _NUMBER_WORD.sub(sub, text.lower())


def numbers(text: str) -> set[str]:
    """Numbers stated in the text, as digit strings without separators ("1,000" -> "1000")."""
    return {n.replace(",", "").rstrip(".") for n in _DIGITS.findall(_words_to_digits(text))}


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'").replace("“", '"').replace("”", '"')).strip().lower()


def evidence_text(passage) -> str:
    """What a claim citing this passage is checked against: its title and its text."""
    return f"{passage.title}\n{passage.text}"


@dataclass(frozen=True)
class Verdict:
    supported: bool
    coverage: float
    missing_numbers: tuple[str, ...] = ()
    missing_quotes: tuple[str, ...] = ()
    reason: str = ""


def verify_claim(claim: str, evidence_texts: list[str], min_coverage: float | None = None) -> Verdict:
    if not evidence_texts:
        return Verdict(False, 0.0, reason="no cited evidence")
    evidence = " \n ".join(evidence_texts)
    missing_numbers = tuple(sorted(numbers(claim) - numbers(evidence)))
    plain_evidence = _plain(evidence)
    quotes = _QUOTE.findall(claim)
    missing_quotes = tuple(q for q in quotes if _plain(q) not in plain_evidence)
    if min_coverage is None:
        min_coverage = QUOTED_MIN_COVERAGE if quotes and not missing_quotes else MIN_COVERAGE
    claim_terms = set(terms(_words_to_digits(claim)))
    evidence_terms = set(terms(_words_to_digits(evidence)))
    coverage = len(claim_terms & evidence_terms) / len(claim_terms) if claim_terms else 1.0
    reasons = []
    if missing_numbers:
        reasons.append(f"numbers not in the cited text: {', '.join(missing_numbers)}")
    if missing_quotes:
        reasons.append("quoted text not in the cited text")
    if coverage < min_coverage:
        reasons.append(f"only {coverage:.0%} of the claim's terms are in the cited text")
    return Verdict(not reasons, round(coverage, 4), missing_numbers, missing_quotes, "; ".join(reasons))
