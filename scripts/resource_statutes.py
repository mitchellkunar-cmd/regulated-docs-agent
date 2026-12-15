"""Compare the corpus's two state statutes with copies saved from the official state websites.

    python scripts/resource_statutes.py --ny saved/ny-3404.html --ca saved/ca-2071.html \
        --retrieved 2026-12-15 [--write]

The New York Standard Fire Insurance Policy (Insurance Law section 3404) and the California Standard
Form Fire Insurance Policy (Insurance Code section 2071) were extracted from FindLaw's copies in corpus
v1. The official sites (nysenate.gov, leginfo.legislature.ca.gov) refuse automated downloads, so the
official copies are saved by a person in a browser and passed in here. HTML, plain text and the
text of a saved PDF are accepted.

For each statute this:

1. checks that the local corpus v1 text (corpus/raw/insurance/statutes/<doc>.txt, gitignored) still
   has the SHA-256 the manifest recorded, so the comparison is against what the experiments used;
2. finds the statute body inside the official page, by locating the opening and closing words of the
   v1 text;
3. normalizes both (Unicode NFKC, quotes, dashes, whitespace) and compares them word by word;
4. reports identical, or every difference with its context.

With --write it records the result in corpus/provenance/statutes.json (official URL, retrieval date,
SHA-256 of the saved file and of the normalized body, and the comparison). It never changes the
manifest, the passages or any frozen result: if the texts differ, a new corpus version is built
separately (docs/CORPUS_VERSIONS.md), and historical results stay labeled as corpus v1.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import html
import json
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "corpus" / "manifest_insurance.json"
PROVENANCE = ROOT / "corpus" / "provenance" / "statutes.json"

OFFICIAL = {
    "ny-fire-policy": "https://www.nysenate.gov/legislation/laws/ISC/3404",
    "ca-fire-policy": "https://leginfo.legislature.ca.gov/faces/codes_displaySection.xhtml?lawCode=INS&sectionNum=2071.",
}
ANCHOR_WORDS = 12  # words matched at each end of the statute body

_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
                         "“": '"', "”": '"', "„": '"', "″": '"',
                         "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
                         "―": "-", "−": "-", " ": " ", "­": ""})


def visible_text(raw: str, suffix: str) -> str:
    """The readable text of a saved page: scripts, styles and tags removed, entities decoded."""
    if suffix.lower() not in (".html", ".htm", ".xhtml"):
        return raw
    raw = re.sub(r"(?is)<(script|style|noscript|template)\b.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h[1-6])>", "\n", raw)
    return html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))


def words(text: str) -> list[str]:
    """Normalized words: NFKC, straight quotes and hyphens, whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    return text.split()


def locate(reference: list[str], page: list[str], n: int = ANCHOR_WORDS) -> tuple[int, int] | None:
    """Start and end (exclusive) of the reference body inside the page's words, or None."""
    head, tail = reference[:n], reference[-n:]
    starts = [i for i in range(len(page) - n + 1) if page[i:i + n] == head]
    ends = [j + n for j in range(len(page) - n + 1) if page[j:j + n] == tail]
    pairs = [(s, e) for s in starts for e in ends if e > s]
    if not pairs:
        # A difference inside one anchor: fall back to the other anchor and the reference's length.
        if starts:
            pairs = [(s, min(len(page), s + len(reference))) for s in starts]
        elif ends:
            pairs = [(max(0, e - len(reference)), e) for e in ends]
        else:
            return None
    # The pair closest in length to the reference: a page may repeat a heading.
    return min(pairs, key=lambda p: abs((p[1] - p[0]) - len(reference)))


def compare(reference: list[str], official: list[str], context: int = 6) -> list[dict]:
    """Word-level differences between the v1 text and the official body, with context."""
    out = []
    matcher = difflib.SequenceMatcher(a=reference, b=official, autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op == "equal":
            continue
        out.append({"op": op, "v1": " ".join(reference[a0:a1]), "official": " ".join(official[b0:b1]),
                    "context": " ".join(reference[max(0, a0 - context):a0]) + " [...]"})
    return out


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_one(doc_id: str, saved: Path, manifest: dict) -> dict:
    entry = next(d for d in manifest["documents"] if d["doc_id"] == doc_id)
    v1_path = ROOT / entry["file"]
    if not v1_path.exists():
        raise SystemExit(f"{doc_id}: corpus v1 text {entry['file']} is missing; run scripts/fetch_corpus.py first")
    v1_bytes = v1_path.read_bytes()
    if sha256(v1_bytes) != entry["sha256"]:
        raise SystemExit(f"{doc_id}: {entry['file']} no longer matches the manifest hash; not comparing")
    reference = words(v1_bytes.decode("utf-8"))
    saved_bytes = saved.read_bytes()
    page = words(visible_text(saved_bytes.decode("utf-8", errors="replace"), saved.suffix))
    span = locate(reference, page)
    result = {"doc_id": doc_id, "official_url": OFFICIAL[doc_id], "saved_file_sha256": sha256(saved_bytes),
              "v1_source_url": entry["url"], "v1_sha256": entry["sha256"], "v1_words": len(reference)}
    if span is None:
        return {**result, "status": "not_located",
                "note": "the opening or closing words of the v1 text were not found in the saved page"}
    body = page[span[0]:span[1]]
    diffs = compare(reference, body)
    return {**result, "status": "identical" if not diffs else "different", "official_words": len(body),
            "official_body_sha256": sha256(" ".join(body).encode("utf-8")),
            "v1_normalized_sha256": sha256(" ".join(reference).encode("utf-8")),
            "differences": diffs}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ny", type=Path, help="saved copy of N.Y. Insurance Law section 3404 (official site)")
    ap.add_argument("--ca", type=Path, help="saved copy of Cal. Insurance Code section 2071 (official site)")
    ap.add_argument("--retrieved", default=date.today().isoformat(), help="date the copies were saved")
    ap.add_argument("--write", action="store_true", help="record the result in corpus/provenance/statutes.json")
    args = ap.parse_args(argv)
    if not (args.ny or args.ca):
        ap.error("give --ny and/or --ca")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    results = [check_one(doc, path, manifest) for doc, path in (("ny-fire-policy", args.ny),
                                                                ("ca-fire-policy", args.ca)) if path]
    for r in results:
        r["retrieved"] = args.retrieved
        print(f"{r['doc_id']}: {r['status']}" + (f" ({len(r['differences'])} difference(s))"
                                                   if r["status"] == "different" else ""))
        for d in r.get("differences", [])[:50]:
            print(f"  {d['op']:8} v1={d['v1']!r} official={d['official']!r}  after: {d['context']}")
    if args.write:
        PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(PROVENANCE.read_text(encoding="utf-8")) if PROVENANCE.exists() else {"statutes": []}
        existing["statutes"] = [s for s in existing["statutes"] if s["doc_id"] not in {r["doc_id"] for r in results}]
        existing["statutes"] += results
        PROVENANCE.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                              newline="\n")
        print(f"recorded in {PROVENANCE.relative_to(ROOT)}")
    return 0 if all(r["status"] == "identical" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
