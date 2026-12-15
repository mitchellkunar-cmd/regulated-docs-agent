"""Deterministic modality signals: does a claim change what its source says is required, permitted,
recommended, prohibited, covered or excluded, flip a negation, or drop an exception?

These are signals for the semantic verifier, not rejection rules. A paraphrase can change the
words and keep the meaning ("is required to" for "shall"), and a keyword can mislead ("may not"
is a prohibition, not a permission). So the checks map words to a small set of categories, compare
the claim with the source sentence it is closest to, and report what differs. The semantic verifier
is told what was noticed and decides.

    signals(claim, source_texts) -> list[Signal]
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rdagent.systems.structured import terms

# Order matters: prohibitions before obligations and permissions ("must not", "may not").
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("prohibited", re.compile(r"\b(shall not|must not|may not|cannot|can not|can't|is prohibited|are prohibited|"
                              r"is not permitted|are not permitted|is not allowed|no \w+ shall|never)\b", re.IGNORECASE)),
    ("required", re.compile(r"\b(shall|must|is required to|are required to|required|has to|have to|needs to|"
                            r"need to|is responsible for|are responsible for)\b", re.IGNORECASE)),
    ("recommended", re.compile(r"\b(should|is recommended|are recommended|recommends?)\b", re.IGNORECASE)),
    ("permitted", re.compile(r"\b(may|can|is permitted to|are permitted to|is allowed to|are allowed to|"
                             r"permitted|allowed|optional)\b", re.IGNORECASE)),
]
_EXCLUDED = re.compile(r"\b(not covered|do not cover|does not cover|we do not pay|we will not pay|excluded|"
                       r"exclusions?|does not insure|do not insure)\b", re.IGNORECASE)
_COVERED = re.compile(r"\b(covered|we cover|we will pay|we pay|insures|we insure|coverage applies)\b", re.IGNORECASE)
_NEGATION = re.compile(r"\b(not|no|never|none|neither|nor|without)\b|n't\b", re.IGNORECASE)  # unless: exceptions
_EXCEPTION = re.compile(r"\b(unless|except|excepting|subject to|provided that|provided|only if|other than|"
                        r"but not)\b[^.;]*", re.IGNORECASE)


@dataclass(frozen=True)
class Signal:
    kind: str  # modality | coverage | negation | exception
    claim: str  # what the claim says
    source: str  # what the closest source sentence says
    sentence: str  # that source sentence

    def describe(self) -> str:
        if self.kind == "exception":
            return f'the source attaches a condition the claim omits: "{self.source}"'
        return f"the claim reads as {self.claim!r} where the source reads as {self.source!r}"


def modality(text: str) -> str | None:
    t = re.sub(r"\bmay not be\b", "may not", text)
    for name, pat in _PATTERNS:
        if pat.search(t):
            return name
    return None


def coverage(text: str) -> str | None:
    if _EXCLUDED.search(text):
        return "excluded"
    if _COVERED.search(text):
        return "covered"
    return None


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;:])\s+", re.sub(r"\s+", " ", text)) if len(s.split()) >= 4]


def closest_sentence(claim: str, source_texts: list[str]) -> str | None:
    """The source sentence sharing the most content terms with the claim."""
    ct = set(terms(claim))
    best, score = None, 0.0
    for text in source_texts:
        for s in _sentences(text):
            st = set(terms(s))
            if not st:
                continue
            overlap = len(ct & st) / (len(ct) or 1)
            if overlap > score:
                best, score = s, overlap
    return best if score >= 0.3 else None


def signals(claim: str, source_texts: list[str]) -> list[Signal]:
    sent = closest_sentence(claim, source_texts)
    if sent is None:
        return []
    out = []
    mc, ms = modality(claim), modality(sent)
    if mc and ms and mc != ms:
        out.append(Signal("modality", mc, ms, sent))
    cc, cs = coverage(claim), coverage(sent)
    if cc and cs and cc != cs:
        out.append(Signal("coverage", cc, cs, sent))
    nc, ns = len(_NEGATION.findall(claim)), len(_NEGATION.findall(sent))
    if (nc % 2) != (ns % 2) and not (mc == "prohibited" or ms == "prohibited"):
        out.append(Signal("negation", f"{nc} negation(s)", f"{ns} negation(s)", sent))
    for m in _EXCEPTION.finditer(sent):
        clause = m.group(0).strip()
        words = [w for w in terms(clause) if len(w) > 3][:6]
        if words and not _EXCEPTION.search(claim) and sum(w in set(terms(claim)) for w in words) / len(words) < 0.5:
            out.append(Signal("exception", "", clause[:160], sent))
            break
    return out
