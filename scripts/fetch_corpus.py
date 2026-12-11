"""Fetch the public source documents for the fda_manufacturing domain.

Sources (all public U.S. government records):
- 21 CFR Parts 211 and 820: the annual CFR edition from govinfo.gov (Government Publishing Office).
  eCFR is the more current source, but its API was unavailable when this was written; the
  annual edition is the official text as of April 1.
- FDA warning letters: the most recent drug cGMP letters citing 21 CFR 211.192 and device letters
  citing 21 CFR 820.100, from fda.gov.

Raw files go to corpus/raw/ (not committed). A manifest with source URLs and SHA-256 hashes is
written to corpus/manifest_fda_manufacturing.json (committed), so the exact corpus is reproducible.

Usage: python scripts/fetch_corpus.py [--drug-letters 25] [--device-letters 15]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import ClassVar

import httpx

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "corpus" / "raw" / "fda_manufacturing"
MANIFEST = ROOT / "corpus" / "manifest_fda_manufacturing.json"
UA = "Mozilla/5.0 (compatible; regulated-docs-agent/0.1; public-records research)"

CFR_EDITION = 2025
CFR_VOLUMES = {"211": 4, "820": 8}
FDA = "https://www.fda.gov"
LETTER_INDEX = (
    FDA + "/datatables/views/ajax?view_name=warning_letter_solr_index"
    "&view_display_id=warning_letter_solr_block&start=0&length={length}&search_api_fulltext={query}"
)
LETTER_SETS = [
    # (doc type tag, full-text query, required subject prefix)
    ("drug", "211.192", "CGMP/Finished Pharmaceuticals"),
    ("device", "820.100", "CGMP/QSR/Medical Devices"),
]


class _MainText(HTMLParser):
    """Collect text inside <div role="main">, keeping paragraph breaks."""

    BLOCK: ClassVar[frozenset[str]] = frozenset({"p", "div", "li", "br", "h1", "h2", "h3", "h4", "tr"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if self.depth:
            if tag == "div":
                self.depth += 1
            if tag in self.BLOCK:
                self.parts.append("\n")
        elif tag == "div" and dict(attrs).get("role") == "main":
            self.depth = 1

    def handle_endtag(self, tag):
        if self.depth and tag == "div":
            self.depth -= 1

    def handle_data(self, data):
        if self.depth:
            self.parts.append(data)

    def text(self) -> str:
        t = "".join(self.parts).replace("\xa0", " ")
        t = re.sub(r"[ \t]+", " ", t)
        t = re.sub(r"\n\s*\n+", "\n\n", t)
        return t.strip()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get(client: httpx.Client, url: str, **headers: str) -> httpx.Response:
    for attempt in range(3):
        r = client.get(url, headers=headers)
        if r.status_code < 500:
            r.raise_for_status()
            return r
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()
    return r


def fetch_cfr(client: httpx.Client) -> list[dict]:
    out_dir = RAW / "cfr"
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for part, vol in CFR_VOLUMES.items():
        url = f"https://www.govinfo.gov/bulkdata/CFR/{CFR_EDITION}/title-21/CFR-{CFR_EDITION}-title21-vol{vol}.xml"
        path = out_dir / f"CFR-{CFR_EDITION}-title21-vol{vol}.xml"
        if not path.exists():
            path.write_bytes(get(client, url).content)
        entries.append({
            "doc_id": f"21-cfr-{part}",
            "doc_type": "cfr",
            "title": f"21 CFR Part {part} ({CFR_EDITION} annual edition, volume {vol})",
            "url": url,
            "file": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256(path.read_bytes()),
        })
    return entries


def fetch_letters(client: httpx.Client, tag: str, query: str, subject: str, limit: int) -> list[dict]:
    out_dir = RAW / "warning_letters"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = get(client, LETTER_INDEX.format(length=200, query=query),
               **{"X-Requested-With": "XMLHttpRequest"}).json()["data"]
    entries = []
    for row in rows:
        _posted, issued, company_html, office, subject_html = row[:5]
        if not re.sub(r"<[^>]+>", "", subject_html).strip().startswith(subject):
            continue
        link = re.search(r'href="([^"]+)"', company_html)
        if not link:
            continue
        url = FDA + link.group(1)
        slug = link.group(1).rstrip("/").rsplit("/", 1)[-1]
        path = out_dir / f"{slug}.txt"
        if not path.exists():
            parser = _MainText()
            parser.feed(get(client, url).text)
            text = parser.text()
            if query not in text:
                continue  # listing matched on metadata only; the letter body must cite the section
            path.write_text(text, encoding="utf-8")
            time.sleep(1)  # be polite to fda.gov
        entries.append({
            "doc_id": f"wl-{slug}",
            "doc_type": "warning_letter",
            "set": tag,
            "title": re.sub(r"<[^>]+>", "", company_html).strip(),
            "issued": issued,
            "office": re.sub(r"<[^>]+>", "", office).strip(),
            "url": url,
            "file": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256(path.read_bytes()),
        })
        if len(entries) >= limit:
            break
    return entries


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drug-letters", type=int, default=25)
    ap.add_argument("--device-letters", type=int, default=15)
    args = ap.parse_args(argv)
    limits = {"drug": args.drug_letters, "device": args.device_letters}

    with httpx.Client(headers={"User-Agent": UA}, timeout=120, follow_redirects=True) as client:
        docs = fetch_cfr(client)
        for tag, query, subject in LETTER_SETS:
            got = fetch_letters(client, tag, query, subject, limits[tag])
            print(f"{tag} letters: {len(got)}")
            docs.extend(got)

    MANIFEST.write_text(json.dumps({"domain": "fda_manufacturing", "documents": docs}, indent=2) + "\n",
                        encoding="utf-8")
    print(f"{len(docs)} documents -> {MANIFEST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
