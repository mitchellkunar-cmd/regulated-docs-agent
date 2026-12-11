"""Split the fetched documents into citable passages.

Every passage is one unit a citation can point to: a CFR section (211.192), a policy provision
(VII.G, or "Requirements in case loss occurs"), a numbered warning-letter violation, or a section
of the synthetic policy. Passages are written to corpus/passages/<domain>.jsonl, which is
committed: the eval set's gold citations are checked against it in CI, with no network access.

Each passage carries a SHA-256 of its text, and the eval set pins the hash of every passage it
cites. If a source document changes, the check fails instead of quietly grading against text that
no longer says what the question assumed.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpus"
PASSAGES = CORPUS / "passages"


@dataclass(frozen=True)
class PassageRecord:
    passage_id: str
    doc_id: str
    doc_type: str
    section: str
    title: str
    text: str
    sha256: str


def _clean(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    text = re.sub(r"[ \t  \xa0]+", " ", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record(doc_id: str, doc_type: str, section: str, title: str, text: str) -> PassageRecord:
    return PassageRecord(f"{doc_id}#{section}", doc_id, doc_type, section, title, text, text_hash(text))


# --- CFR sections -------------------------------------------------------------------------------

_SECTION = re.compile(r"<SECTION>(.*?)</SECTION>", re.DOTALL)
_SECTNO = re.compile(r"<SECTNO>\s*§\s*([\d.]+)\s*</SECTNO>")
_SUBJECT = re.compile(r"<SUBJECT>(.*?)</SUBJECT>", re.DOTALL)


def cfr_sections(xml: str, part: str, doc_id: str) -> Iterator[PassageRecord]:
    """One passage per section of a CFR part, e.g. 211.192."""
    for m in _SECTION.finditer(xml):
        body = m.group(1)
        no = _SECTNO.search(body)
        if not no or not no.group(1).startswith(f"{part}."):
            continue
        subject = _SUBJECT.search(body)
        title = _clean(subject.group(1)) if subject else ""
        body = _SUBJECT.sub("", _SECTNO.sub("", body, count=1), count=1)
        text = _clean(re.sub(r"</(P|FP|HD|CITA)>", "\n", body))
        if text and "[Reserved]" not in title:
            yield _record(doc_id, "cfr", no.group(1), title, f"§ {no.group(1)} {title}\n{text}")


# --- CFR appendix (the flood policy forms) ------------------------------------------------------

_BLOCK = re.compile(r"<(HD|P|FP)\b[^>]*>(.*?)</\1>", re.DOTALL)
_ROMAN = re.compile(r"^([IVX]+)\.\s+(.*)")
_LETTER = re.compile(r"^([A-Z])\.\s+(.*)")
_NUMBER = re.compile(r"^(\d+)\.\s+(.*)")


_ROMANS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]


def _is_new_roman(numeral: str, path: list[str]) -> bool:
    """A heading like "I." or "V." can be a Roman numeral or a letter. It starts a new top-level
    section only if it moves the Roman numbering forward and isn't simply the next letter in the
    current lettered list (VII.H is followed by lettered item I, not Roman numeral I)."""
    if numeral not in _ROMANS:
        return False
    if not path:
        return True
    if _ROMANS.index(numeral) <= _ROMANS.index(path[0]):
        return False
    letter = path[1] if len(path) > 1 else None
    is_next_letter = len(numeral) == 1 and letter is not None and ord(numeral) == ord(letter) + 1
    return not is_next_letter


def cfr_appendix(xml: str, appendix_label: str, doc_id: str) -> Iterator[PassageRecord]:
    """Split an appendix by its heading outline: "VII", "VII.G", "III.D.1" and so on."""
    start = next((m.start() for m in re.finditer(r"<APPENDIX>", xml)
                  if appendix_label in xml[m.start():m.start() + 300]), None)
    if start is None:
        raise ValueError(f"appendix {appendix_label!r} not found")
    body = xml[start:xml.index("</APPENDIX>", start)]

    path: list[str] = []
    titles: list[str] = []
    current, current_title, lines = "Preamble", "", []

    def flush() -> Iterator[PassageRecord]:
        text = "\n".join(lines).strip()
        if text:
            yield _record(doc_id, "policy", current, current_title, f"{current} {current_title}\n{text}")

    for tag, raw in _BLOCK.findall(body):
        text = _clean(raw)
        if not text:
            continue
        if tag == "HD":
            for depth, pattern in enumerate((_ROMAN, _LETTER, _NUMBER)):
                m = pattern.match(text)
                # "I." under VII is lettered item I, not Roman numeral I: a Roman heading must be the next one.
                if m and depth == 0 and not _is_new_roman(m.group(1), path):
                    continue
                if m and depth <= len(path):
                    yield from flush()
                    path, titles = path[:depth] + [m.group(1)], titles[:depth] + [m.group(2)]
                    current, current_title, lines = ".".join(path), " / ".join(titles), []
                    break
            else:
                lines.append(text)
        else:
            lines.append(text)
    yield from flush()


# --- Standard fire policy statutes --------------------------------------------------------------

FIRE_POLICY_HEADINGS = [
    "Concealment, fraud", "Uninsurable and excepted property", "Perils not included", "Other insurance",
    "Conditions suspending or restricting insurance", "Other perils or subjects", "Added provisions",
    "Waiver provisions", "Cancellation of policy", "Mortgagee interests and obligations",
    "Pro rata liability", "Requirements in case loss occurs", "Appraisal", "Adjusters",
    "Company shall determine the amount of actual cash value and loss", "Company's options",
    "Abandonment", "When loss payable", "Suit", "Subrogation",
]
FIRE_POLICY_BOUNDS = {
    # doc_id: (line that starts the policy form, line that ends it)
    "ny-fire-policy": ("FIRST PAGE OF STANDARD FIRE POLICY", "THIRD PAGE OF STANDARD FIRE POLICY"),
    "ca-fire-policy": ("California Standard Form Fire Insurance Policy", "(b) Any amendments"),
}


def _heading(line: str) -> str | None:
    s = line.strip().replace("’", "'")
    for h in FIRE_POLICY_HEADINGS:
        if s.lower().rstrip(".") == h.lower() or s.lower().startswith(h.lower() + "."):
            return h
    return None


def fire_policy(text: str, doc_id: str) -> Iterator[PassageRecord]:
    """The statute's own text before and after the form, the form's first page, then each provision."""
    begin, end = FIRE_POLICY_BOUNDS[doc_id]
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip().startswith(begin))
    stop = next(i for i, ln in enumerate(lines) if i > start and ln.strip().startswith(end))

    def rec(section: str, chunk: list[str]) -> PassageRecord | None:
        body = _clean("\n".join(chunk))
        return _record(doc_id, "statute", section, section, f"{section}\n{body}") if body else None

    sections: list[tuple[str, list[str]]] = [("Statute", lines[:start]), ("First page", [])]
    for ln in lines[start:stop]:
        h = _heading(ln)
        if h:
            rest = ln.strip()[len(h):].lstrip(".").strip()
            sections.append((h, [rest] if rest else []))
        else:
            sections[-1][1].append(ln)
    sections.append(("Statute, continued", lines[stop:]))
    for section, chunk in sections:
        r = rec(section, chunk)
        if r:
            yield r


# --- Warning letters ----------------------------------------------------------------------------

_VIOLATION = re.compile(r"^(\d{1,2})\.\s+(Your|You)\b")
_TOP_HEADING = re.compile(
    r"^(Conclusion|CGMP Consultant|Data Integrity|Drug Recall|Quality Systems|Drug Production Suspended|"
    r"Request for a? ?Meeting|Unapproved|Misbrand|Repeat|Responsibilities as a Contract|Ineffective Quality|"
    r"Violations of the Federal|Adulteration Violations|Drug Shortage|FDA Inspection|CGMP Violations|"
    r"Current Good Manufacturing Practice Violations)[^.]{0,80}$"
)


def warning_letter(text: str, doc_id: str, title: str) -> Iterator[PassageRecord]:
    """Header, introduction, each numbered violation, then the closing sections."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    sections: list[tuple[str, list[str]]] = [("Header", [])]
    for ln in lines:
        if ln.startswith("Sincerely"):
            break
        v = _VIOLATION.match(ln)
        if v:
            sections.append((f"Violation {v.group(1)}", [ln]))
        elif _TOP_HEADING.match(ln):
            sections.append((ln, []))
        elif ln == "WARNING LETTER" and sections[-1][0] == "Header":
            sections.append(("Introduction", []))
        else:
            sections[-1][1].append(ln)
    seen: dict[str, int] = {}
    for section, chunk in sections:
        if not chunk:
            continue
        seen[section] = seen.get(section, 0) + 1
        name = section if seen[section] == 1 else f"{section} ({seen[section]})"
        body = "\n".join(chunk)
        yield _record(doc_id, "warning_letter", name, title, f"{title}, {name}\n{body}")


# --- Synthetic policy (markdown) ----------------------------------------------------------------

def markdown_policy(text: str, doc_id: str) -> Iterator[PassageRecord]:
    """Split on ## and ### headings. "## Section 7. ..." is cited as "Section 7"; "### 3.3 ..." as "3.3"."""
    current, title, chunk = "Preamble", "", []
    for ln in text.splitlines():
        m = re.match(r"^#{2,3}\s+(.*)", ln)
        if m:
            body = "\n".join(chunk).strip()
            if body:
                yield _record(doc_id, "synthetic_policy", current, title, f"{current} {title}\n{body}".strip())
            heading = m.group(1).strip()
            s = re.match(r"^(Section \d+)\.\s+(.*)", heading) or re.match(r"^(\d+\.\d+)\s+(.*)", heading)
            current, title = (s.group(1), s.group(2)) if s else (heading, "")
            chunk = []
        elif not ln.startswith("# "):
            chunk.append(ln)
    body = "\n".join(chunk).strip()
    if body:
        yield _record(doc_id, "synthetic_policy", current, title, f"{current} {title}\n{body}".strip())


# --- Build --------------------------------------------------------------------------------------

def build(domain: str) -> list[PassageRecord]:
    manifest = json.loads((CORPUS / f"manifest_{domain}.json").read_text(encoding="utf-8"))
    out: list[PassageRecord] = []
    cache: dict[str, str] = {}
    for doc in manifest["documents"]:
        path = ROOT / doc["file"]
        if doc["file"] not in cache:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != doc["sha256"]:
                raise ValueError(f"{doc['file']} does not match its manifest hash; refetch the corpus")
            cache[doc["file"]] = data.decode("utf-8")
        text, doc_id = cache[doc["file"]], doc["doc_id"]
        if doc["doc_type"] == "cfr" or doc_id in ("44-cfr-59", "44-cfr-61"):
            out += cfr_sections(text, doc_id.rsplit("-", 1)[1], doc_id)
        elif doc_id.startswith("sfip-"):
            label = {"sfip-dwelling": "A(1)", "sfip-general-property": "A(2)", "sfip-rcbap": "A(3)"}[doc_id]
            out += cfr_appendix(text, f"Appendix {label} to Part 61", doc_id)
        elif doc["doc_type"] == "statute":
            out += fire_policy(text, doc_id)
        elif doc["doc_type"] == "warning_letter":
            out += warning_letter(text, doc_id, doc["title"])
        elif doc["doc_type"] == "synthetic_policy":
            out += markdown_policy(text, doc_id)
        else:
            raise ValueError(f"no parser for {doc_id} ({doc['doc_type']})")
    ids = [p.passage_id for p in out]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate passage ids: {sorted(dupes)[:5]}")
    return out


def write(domain: str) -> Path:
    PASSAGES.mkdir(parents=True, exist_ok=True)
    path = PASSAGES / f"{domain}.jsonl"
    records = build(domain)
    path.write_text("".join(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in records), encoding="utf-8",
                    newline="\n")
    return path


def load_passages(domain: str, root: Path = PASSAGES) -> dict[str, PassageRecord]:
    path = root / f"{domain}.jsonl"
    return {
        r["passage_id"]: PassageRecord(**r)
        for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
    }


if __name__ == "__main__":
    for d in ("fda_manufacturing", "insurance"):
        p = write(d)
        print(d, sum(1 for _ in p.open(encoding="utf-8")), "passages ->", p.relative_to(ROOT))
