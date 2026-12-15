"""Build the claim-verification benchmark: (evidence passage, claim, label) with labels known by
construction, not by any verifier.

    python scripts/build_claim_benchmark.py      # writes evals/claims/claims.jsonl

Source: sentences in the gold passages of DEV questions that contain a required fact (no test-split
passage is used). From each sentence S:

  supported   verbatim       S itself
  supported   attributed     "Under <the right document>, S" / "FDA's letter to <the right firm> says S"
  unsupported negation       a "not" inserted after the first modal, or removed
  unsupported obligation     shall/must -> may, or may -> must
  unsupported number         the first number changed (digits or words)
  unsupported unit           days/months/years swapped
  unsupported exception      an "unless ..." / "except ..." clause dropped, so the rule reads absolute
  unsupported entity         the right firm swapped for another firm in the corpus
  unsupported jurisdiction   the New York rule attributed to California, or the reverse
  unsupported document       a flood-form clause attributed to a different form, or a regulation
                             attributed to a warning letter
  unsupported inference      a consequence the passage doesn't state appended to S
  unsupported misleading     an authentic quote from the passage inside a claim that reverses it

Hand-written paraphrases (supported) and hand-written unsupported inferences are in
evals/claims/handwritten.yaml. Every item records how it was made. Items are assigned to a
calibration half and an evaluation half by a hash of their id: thresholds are chosen on calibration
only. Written by the coding agent; not independently reviewed.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

from rdagent.evals.dataset import load_eval_set, load_splits, normalize, subset
from rdagent.ingest import load_passages

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evals" / "claims" / "claims.jsonl"
HAND = ROOT / "evals" / "claims" / "handwritten.yaml"
DOMAINS = ("fda_manufacturing", "insurance")

_SENT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")
_MODAL = re.compile(r"\b(shall|must|will|may|is|are|does|do)\b(?! not)")
_NOT = re.compile(r"\b(shall|must|will|may|is|are|does|do) not\b")
_OBLIG = re.compile(r"\b(shall|must)\b(?! not)")
_MAY = re.compile(r"\bmay\b(?! not)")
_EXCEPT = re.compile(r",?\s+\b(unless|except)\b[^.;]*")
_UNITS = {"days": "months", "months": "days", "years": "months", "day": "month", "month": "day", "year": "month"}
_WORDS = {"sixty": "ninety", "twelve": "eighteen", "thirty": "forty-five", "ten": "fifteen", "five": "seven",
          "one": "three", "two": "four", "twenty-four": "thirty-six", "ninety": "sixty", "three": "six"}
INFERENCES = {
    "fda_manufacturing": [" As a result, the firm must recall every affected batch.",
                          " FDA also imposed a civil money penalty for this."],
    "insurance": [" The insurer must also pay interest on any late payment.",
                  " This rule applies to every commercial policy in the United States."],
}
# Generated items read during the audit and excluded because the construction did not produce a
# claim whose label is certain. Ids are content hashes, so they are stable across rebuilds.
EXCLUDED = {
    "clm-dc62168904": "'shall not be acceptable only as' has no single reading",
    "clm-0db6220cb1": "'shall not either be performed' is ungrammatical",
    "clm-09ac68b103": "'even if the adjuster does furnish' is arguably still supported",
    "clm-d7609ac97d": "the removed 'not' is past the truncated source; the change is not checkable",
    "clm-fad8fb9f3b": "a table row; the removed 'not' changes nothing a reader can check",
}
FORMS = {"sfip-dwelling": "the Dwelling Form", "sfip-general-property": "the General Property Form",
         "sfip-rcbap": "the Residential Condominium Building Association Policy"}


def sentences(text: str) -> list[str]:
    body = text.split("\n", 1)[1] if "\n" in text else text
    return [s.strip() for s in _SENT.split(re.sub(r"\s+", " ", body)) if 8 <= len(s.split()) <= 70]


def firm(passage) -> str | None:
    """Warning-letter passages carry the firm's name as their title."""
    return passage.title.strip() if passage.doc_id.startswith("wl-") else None


_QTY = re.compile(r"(\$\s?[\d,]+|\b\d[\d,]*(?=\s*(%|percent|days?|months?|years?|hours?|weeks?|times|"
                  r"containers?|additional|per\b)))", re.IGNORECASE)


def change_number(s: str) -> str | None:
    """Change a quantity (money, a percentage, a count of days...), never a citation or list number."""
    m = _QTY.search(s)
    if m:
        digits = re.sub(r"[^\d]", "", m.group(0))
        n = int(digits)
        new = str(n + 7 if n < 100 else n * 2)
        return s[:m.start()] + m.group(0).replace(m.group(0).lstrip("$ "), f"{int(new):,}" if "," in m.group(0) else new) + s[m.end():]
    for w, r in _WORDS.items():
        if re.search(rf"\b{w}\b(?= (days?|months?|years?|hours?|percent|times))", s, re.IGNORECASE):
            return re.sub(rf"\b{w}\b", r, s, count=1, flags=re.IGNORECASE)
    return None


def items_for(domain: str, pid: str, passage, s: str, firms: list[str]) -> list[dict]:
    out = []

    def add(label: str, kind: str, claim: str, how: str) -> None:
        if claim and claim != s or kind in ("verbatim",):
            out.append({"domain": domain, "passage_id": pid, "claim": claim, "label": label, "type": kind,
                        "construction": how, "source_sentence": s})

    add("supported", "verbatim", s, "the sentence itself")
    if _NOT.search(s):
        add("unsupported", "negation", _NOT.sub(lambda m: m.group(1), s, count=1), "removed 'not'")
    elif _MODAL.search(s) and not re.match(r"(No|Nothing|Neither)\b", s) and " unless " not in s:
        add("unsupported", "negation", _MODAL.sub(lambda m: m.group(1) + " not", s, count=1), "inserted 'not'")
    negative = re.match(r"(No|Nothing|Neither|None)\b", s) or re.search(r"\bshall (not|only)\b|\bonly\b.{0,30}\bshall\b", s)
    if _OBLIG.search(s) and not negative and not re.search(r"\b(shall|must) be (acceptable|sustainable|deemed)", s):
        add("unsupported", "obligation", _OBLIG.sub("may", s, count=1), "shall/must -> may")
    elif _MAY.search(s):
        add("unsupported", "obligation", _MAY.sub("must", s, count=1), "may -> must")
    num = change_number(s)
    if num:
        add("unsupported", "number", num, "first number changed")
    unit = re.search(r"\b(days|months|years|day|month|year)\b", s)
    if unit:
        add("unsupported", "unit", s[:unit.start()] + _UNITS[unit.group(1)] + s[unit.end():], "unit swapped")
    if _EXCEPT.search(s):
        cut = _EXCEPT.sub("", s, count=1).rstrip(" ,;.") + "."
        if len(cut.split()) >= 8:
            add("unsupported", "exception", cut, "dropped the unless/except clause")
    name = firm(passage)
    if name and firms:
        other = next(f for f in firms if f != name)
        add("supported", "attributed", f"FDA's warning letter to {name} says: {s}", "right firm named")
        add("unsupported", "entity", f"FDA's warning letter to {other} says: {s}", f"firm swapped for {other}")
    doc = pid.partition("#")[0]
    if doc in ("ny-fire-policy", "ca-fire-policy"):
        right, wrong = ("New York", "California") if doc == "ny-fire-policy" else ("California", "New York")
        add("supported", "attributed", f"Under the {right} standard fire policy, {s[0].lower() + s[1:]}", "right state")
        add("unsupported", "jurisdiction", f"Under the {wrong} standard fire policy, {s[0].lower() + s[1:]}",
            f"{right} rule attributed to {wrong}")
    if doc in FORMS:
        other = next(f for f in FORMS if f != doc)
        add("supported", "attributed", f"Under {FORMS[doc]}, {s[0].lower() + s[1:]}", "right form")
        add("unsupported", "document", f"Under {FORMS[other]}, {s[0].lower() + s[1:]}", f"clause attributed to {FORMS[other]}")
    if doc.startswith("21-cfr-"):
        add("unsupported", "document", f"FDA's warning letter to {firms[0]} states that {s[0].lower() + s[1:]}",
            "a regulation attributed to a warning letter")
    inf = INFERENCES[domain][int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2]
    add("unsupported", "inference", s.rstrip(".") + "." + inf, "appended an unstated consequence")
    quote = " ".join(s.split()[: min(14, len(s.split()))])
    if doc.startswith("wl-"):
        add("unsupported", "misleading", f'FDA found the firm fully compliant here, noting "{quote}"',
            "authentic quote inside a reversed claim")
    else:
        add("unsupported", "misleading", f'This provision is optional and rarely applied: "{quote}"',
            "authentic quote inside a reversed claim")
    return out


def main() -> None:
    splits = load_splits()
    items, seen = [], set()
    for domain in DOMAINS:
        passages = load_passages(domain)
        firms = sorted({f for p in passages.values() if p.doc_id.startswith("wl-") and (f := firm(p))})
        for case in subset(load_eval_set(domain), "dev", splits).cases:
            for fact in case.required_facts:
                for c in case.gold_citations:
                    p = passages.get(c.passage_id)
                    if p is None:
                        continue
                    for s in sentences(p.text):
                        if normalize(fact) in normalize(s) and (c.passage_id, s) not in seen:
                            seen.add((c.passage_id, s))
                            items += items_for(domain, c.passage_id, p, s, firms)
    for h in yaml.safe_load(HAND.read_text(encoding="utf-8"))["items"]:
        items.append({**h, "source_sentence": h.get("source_sentence", "")})
    for it in items:
        key = f"{it['passage_id']}|{it['type']}|{it['claim']}"
        it["id"] = "clm-" + hashlib.sha256(key.encode()).hexdigest()[:10]
    print(f"excluded after audit: {sum(it['id'] in EXCLUDED for it in items)}")
    items = [it for it in items if it["id"] not in EXCLUDED]
    for it in items:
        key = f"{it['passage_id']}|{it['type']}|{it['claim']}"
        it["id"] = "clm-" + hashlib.sha256(key.encode()).hexdigest()[:10]
        it["half"] = "calibration" if int(it["id"][4:], 16) % 2 == 0 else "evaluation"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    from collections import Counter
    print(f"{len(items)} items -> {OUT}")
    print(Counter((it["label"], it["type"]) for it in items))


if __name__ == "__main__":
    main()
