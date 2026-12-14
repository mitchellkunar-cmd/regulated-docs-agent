"""Does the question name something the collection doesn't hold?

A question that asks about a specific document the collection doesn't contain can't be answered from
it, however well some passage matches its words. That is the commonest shape of a question an agent
should decline, and it's also how fabricated references show up ("section 211.999", "our D&O policy").
The resolver checks four kinds of reference, all against the collection itself:

1. Regulation citations. "21 CFR Part 11" or "Part 11" names a part the collection doesn't hold; a
   section like "211.999" in a part it does hold names a section that doesn't exist.
2. Standards. "USP <797>", "ICH Q10", "ISO 13485": the identifier must appear in the collection's
   text next to the standard's name.
3. Jurisdictions. When the domain lists the jurisdictions it covers, a question naming another U.S.
   state is about law the collection doesn't hold.
4. Named documents of the domain's kinds. "our workers' compensation policy" must share a word with
   some document's title or alias; "the policy" alone names nothing and passes.

Every rule is general: patterns plus the collection's own titles, aliases and text. None is written
for a particular question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rdagent.domain import Domain
from rdagent.ingest import PassageRecord
from rdagent.systems.structured import terms

US_STATES = [s.replace("_", " ") for s in str.split(
    "Alabama Alaska Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia Hawaii Idaho "
    "Illinois Indiana Iowa Kansas Kentucky Louisiana Maine Maryland Massachusetts Michigan Minnesota "
    "Mississippi Missouri Montana Nebraska Nevada New_Hampshire New_Jersey New_Mexico New_York "
    "North_Carolina North_Dakota Ohio Oklahoma Oregon Pennsylvania Rhode_Island South_Carolina "
    "South_Dakota Tennessee Texas Utah Vermont Virginia Washington West_Virginia Wisconsin Wyoming"
)]
STANDARD_BODIES = ("USP", "ICH", "ISO", "IEC", "ASTM", "ANSI", "PIC/S", "EU GMP Annex", "WHO TRS")

_PART = re.compile(r"\b(?:(\d+)\s*C\.?F\.?R\.?\s*)?Part\s+(\d+)\b", re.IGNORECASE)
_SECTION = re.compile(r"(?<![\d.$])\b(\d{2,3})\.(\d{1,4})(?:\([a-z0-9]+\))*(?![\d.]*%)")
_STANDARD = re.compile(
    r"\b(" + "|".join(re.escape(b) for b in STANDARD_BODIES) + r")\s*(?:chapter\s*)?<?\s*([A-Z]?\d+[A-Za-z0-9.]*)>?",
    re.IGNORECASE)
_STATE = re.compile(r"\b(" + "|".join(re.escape(s) for s in US_STATES) + r")\b")
# Washington the state, not Washington, D.C. (an FDA district address in letters)
_NOT_STATE = re.compile(r"Washington,?\s*D\.?\s*C\b")


@dataclass(frozen=True)
class Unresolved:
    kind: str  # regulation | section | standard | jurisdiction | document
    reference: str


class ReferenceResolver:
    def __init__(self, passages: list[PassageRecord], domain: Domain, doc_titles: dict[str, str]) -> None:
        self.text = re.sub(r"\s+", " ", " ".join(p.text for p in passages)).lower()
        self.sections = {p.section for p in passages}
        self.parts = {m.group(1) for p in passages for m in re.finditer(r"\b(\d{2,3})\.\d", p.section or "")}
        for title in doc_titles.values():
            self.parts |= {m.group(2) for m in _PART.finditer(title)}
        self.jurisdictions = {j.lower() for j in domain.covered_jurisdictions}
        self.kinds = [k.lower() for k in domain.document_kinds]
        vocab_text = " ".join(doc_titles.values()) + " " + " ".join(
            a for aliases in domain.document_aliases.values() for a in aliases)
        self.title_terms = set(terms(vocab_text))

    def unresolved(self, question: str) -> list[Unresolved]:
        out: list[Unresolved] = []
        for m in _PART.finditer(question):
            if m.group(2) not in self.parts:
                out.append(Unresolved("regulation", m.group(0)))
        for m in _SECTION.finditer(question):
            part, ref = m.group(1), f"{m.group(1)}.{m.group(2)}"
            if part in self.parts and ref not in self.sections:
                out.append(Unresolved("section", ref))
        for m in _STANDARD.finditer(question):
            body, ident = m.group(1).lower(), m.group(2).lower()
            pattern = re.escape(body) + r"\W{0,3}(?:chapter\s*)?<?\s*" + re.escape(ident) + r"\b"
            if not re.search(pattern, self.text):
                out.append(Unresolved("standard", m.group(0).strip()))
        if self.jurisdictions:
            text = _NOT_STATE.sub(" ", question)
            for m in _STATE.finditer(text):
                if m.group(1).lower() not in self.jurisdictions:
                    out.append(Unresolved("jurisdiction", m.group(1)))
        for kind in self.kinds:
            for m in re.finditer(r"\b(?:our|the|an?|its|their|this)\s+((?:[\w'’&-]+\s+){1,4}?)" + kind + r"\b",
                                 question, re.IGNORECASE):
                descriptor = set(terms(m.group(1).replace("’", "'").replace("'s", "")))
                if descriptor and not descriptor & self.title_terms:
                    out.append(Unresolved("document", m.group(0)))
        return out
