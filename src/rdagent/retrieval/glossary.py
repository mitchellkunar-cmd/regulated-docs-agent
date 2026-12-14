"""Defined terms, read from a document's definitions sections.

Regulations and policies define their key terms once, in a section headed "Definitions", and then
use them everywhere else. A window that says "Covered Property" or "Batch" means something narrower
than the plain words. The `+defs` embedding contexts append the definitions of the defined terms
that a window uses, so the window's vector carries that meaning.

Three layouts are recognized, all from the corpus text and none from questions:
- a short term line followed by a line that starts with "means" (CFR definition sections);
- a numbered term line ending in a period, followed by the definition (SFIP policy forms);
- an inline "**Term** means ..." (the synthetic package policy).

A definition applies inside its own document, and also in the other parts of the same CFR title
that the definitions section itself names ("apply to this part and to parts 211, 225, and 226").
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from rdagent.ingest import PassageRecord

DEFINITION_WORDS = 30  # words of each definition kept
MAX_DEFINITIONS = 2  # definitions appended per window
MIN_TERM_CHARS = 4

_INLINE = re.compile(r"\*\*([^*]{2,60})\*\*\s+(means\b.*)", re.IGNORECASE)
_NUMBER = re.compile(r"^(?:\(?\d+[.)]?|[A-Z]\.)$")


def _is_term(line: str) -> bool:
    words = line.split()
    return 0 < len(words) <= 8 and line[0].isupper() and not line.rstrip().endswith((";", ":"))


def _clip(text: str) -> str:
    words = re.sub(r"^means:?\s*", "", text.strip(), flags=re.IGNORECASE).split()
    return " ".join(words[:DEFINITION_WORDS]) + (" ..." if len(words) > DEFINITION_WORDS else "")


def parse_definitions(text: str) -> dict[str, str]:
    """Term -> definition, from one definitions section."""
    lines = [x.strip() for x in text.split("\n")[1:]]
    out: dict[str, str] = {}
    for i, line in enumerate(lines):
        m = _INLINE.search(line)
        if m:
            out.setdefault(m.group(1).strip(), _clip(m.group(2)))
            continue
        if i + 1 >= len(lines) or not _is_term(line):
            continue
        nxt = lines[i + 1]
        if len(nxt.split()) < 3:  # "means:" with the definition on the following lines
            nxt = " ".join(lines[i + 1:i + 4])
        numbered = line.endswith(".") and i > 0 and _NUMBER.match(lines[i - 1]) and nxt
        if nxt.lower().startswith("means") or numbered:
            out.setdefault(_term(line), _clip(nxt))
    return {t: d for t, d in out.items() if len(t) >= MIN_TERM_CHARS and d}


def _term(line: str) -> str:
    return re.sub(r"[^\w)]+$", "", line.strip())


_CFR = re.compile(r"^(\d+)-cfr-(\d+)$")
_SCOPE = re.compile(r"apply to this part and to parts? ([\d,\s]+(?:and\s+\d+)?)", re.IGNORECASE)


def scope(doc_id: str, text: str) -> list[str]:
    """The documents a definitions section governs: its own, plus the other CFR parts of the same
    title that its text names."""
    m, s = _CFR.match(doc_id), _SCOPE.search(" ".join(text.split()))
    if not (m and s):
        return [doc_id]
    return [doc_id] + [f"{m.group(1)}-cfr-{n}" for n in re.findall(r"\d+", s.group(1))]


class Glossary:
    """Defined terms per document, and a matcher for the terms a window uses."""

    def __init__(self, passages: Iterable[PassageRecord]) -> None:
        self.terms: dict[str, dict[str, str]] = {}
        self.sources: set[str] = set()
        for p in passages:
            heading = p.text.split("\n", 1)[0]
            if re.search(r"\bdefinitions?\b", heading, re.IGNORECASE):
                found = parse_definitions(p.text)
                if found:
                    for doc in scope(p.doc_id, p.text):
                        self.terms.setdefault(doc, {}).update(found)
                    self.sources.add(p.passage_id)
        self._patterns = {
            doc: [(t, re.compile(rf"\b{re.escape(t)}\b", re.IGNORECASE)) for t in sorted(terms, key=lambda t: (-len(t), t))]
            for doc, terms in self.terms.items()
        }

    def line(self, p: PassageRecord, text: str) -> str:
        """The definitions line for `text` from passage `p`, or "" when none apply. Longer terms win
        over the shorter terms inside them; terms are listed in order of first use."""
        if p.passage_id in self.sources:
            return ""
        hits: list[tuple[int, str]] = []
        taken: list[tuple[int, int]] = []
        for term, pattern in self._patterns.get(p.doc_id, []):
            m = pattern.search(text)
            if m and not any(a < m.end() and m.start() < b for a, b in taken):
                taken.append(m.span())
                hits.append((m.start(), term))
        if not hits:
            return ""
        chosen = [t for _, t in sorted(hits)[:MAX_DEFINITIONS]]
        return "Definitions: " + " ".join(f"{t}: {self.terms[p.doc_id][t]}" for t in chosen)
