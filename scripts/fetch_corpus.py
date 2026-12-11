"""Fetch the public source documents for both domains.

fda_manufacturing (all public U.S. government records):
- 21 CFR Parts 210 and 211 (drug cGMP): the annual CFR edition from govinfo.gov (Government Publishing Office).
  eCFR is the more current source, but its API was unavailable when this was written; the
  annual edition is the official text as of April 1.
- FDA warning letters: the most recent drug cGMP letters citing 21 CFR 211.192 (investigations),
  from fda.gov.

insurance:
- The National Flood Insurance Program's Standard Flood Insurance Policy (Dwelling, General
  Property and Residential Condominium Building Association forms), plus the program definitions
  and coverage rules. FEMA publishes the policy text as regulation at 44 CFR Part 61, Appendix A,
  so it comes from the same govinfo.gov annual CFR edition. Public domain.
- The standard fire insurance policies that state law writes out in full: New York Insurance Law
  section 3404 and California Insurance Code section 2071. Statutes are public domain. The
  official state sites refuse automated downloads, so the text comes from FindLaw's copy of each
  statute; the manifest records the URL and hash of what was used.
- A synthetic commercial package policy written for this project (corpus/synthetic/), clearly
  labeled as such, covering what the public documents can't: equipment breakdown, spoilage,
  business income and product recall. It is committed, not fetched.

Raw files go to corpus/raw/ (not committed). A manifest per domain with source URLs and SHA-256
hashes is written to corpus/manifest_<domain>.json (committed), so the exact corpus is reproducible.

Usage: python scripts/fetch_corpus.py [--drug-letters 40]
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import ClassVar

import httpx

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
RAW = CORPUS / "raw" / "fda_manufacturing"
UA = "Mozilla/5.0 (compatible; regulated-docs-agent/0.1; public-records research)"

CFR_EDITION = 2025
CFR_PARTS = [("210", 4), ("211", 4)]  # (part, volume); both parts are in volume 4
GOVINFO_CFR = "https://www.govinfo.gov/bulkdata/CFR/{edition}/title-{title}/CFR-{edition}-title{title}-vol{vol}.xml"
# 44 CFR volume 1 holds the NFIP rules; each entry is one citable document within that volume.
FLOOD_DOCS = [
    ("44-cfr-59", "44 CFR Part 59: NFIP general provisions and definitions"),
    ("44-cfr-61", "44 CFR Part 61: Insurance coverage and rates"),
    ("sfip-dwelling", "Standard Flood Insurance Policy, Dwelling Form (44 CFR Part 61, App. A(1))"),
    ("sfip-general-property", "Standard Flood Insurance Policy, General Property Form (44 CFR Part 61, App. A(2))"),
    ("sfip-rcbap", "Standard Flood Insurance Policy, Residential Condominium Form (44 CFR Part 61, App. A(3))"),
]
STATUTES = [
    ("ny-fire-policy", "New York Standard Fire Insurance Policy (N.Y. Insurance Law section 3404)",
     "https://codes.findlaw.com/ny/insurance-law/isc-sect-3404/"),
    ("ca-fire-policy", "California Standard Form Fire Insurance Policy (Cal. Insurance Code section 2071)",
     "https://codes.findlaw.com/ca/insurance-code/ins-sect-2071/"),
]
SYNTHETIC = [
    ("synthetic-package-policy", "Commercial Package Policy (SYNTHETIC, written for this project)",
     CORPUS / "synthetic" / "commercial_package_policy.md"),
]
FDA = "https://www.fda.gov"
LETTER_INDEX = (
    FDA + "/datatables/views/ajax?view_name=warning_letter_solr_index"
    "&view_display_id=warning_letter_solr_block&start=0&length={length}&search_api_fulltext={query}"
)
LETTER_SETS = [
    # (doc type tag, full-text query, required subject prefix)
    ("drug", "211.192", "CGMP/Finished Pharmaceuticals"),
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
    for part, vol in CFR_PARTS:
        url = GOVINFO_CFR.format(edition=CFR_EDITION, title=21, vol=vol)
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


def fetch_flood(client: httpx.Client) -> list[dict]:
    out_dir = CORPUS / "raw" / "insurance" / "cfr"
    out_dir.mkdir(parents=True, exist_ok=True)
    url = GOVINFO_CFR.format(edition=CFR_EDITION, title=44, vol=1)
    path = out_dir / f"CFR-{CFR_EDITION}-title44-vol1.xml"
    if not path.exists():
        path.write_bytes(get(client, url).content)
    digest = sha256(path.read_bytes())
    rel = str(path.relative_to(ROOT)).replace("\\", "/")
    return [{"doc_id": doc_id, "doc_type": "policy" if doc_id.startswith("sfip") else "regulation",
             "title": f"{title} ({CFR_EDITION} annual edition)", "url": url, "file": rel, "sha256": digest}
            for doc_id, title in FLOOD_DOCS]


def statute_text(page: str) -> str:
    """Pull the statute body out of a FindLaw code page."""
    m = re.search(r'class="codes-content section"(.*?)class="codes-controls', page, re.DOTALL)
    if not m:
        raise ValueError("statute body not found; the page layout may have changed")
    text = html.unescape(re.sub(r"<[^>]+>", "\n", m.group(1)))
    text = re.sub(r"[\u2002\u2009\xa0]", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text).strip().lstrip(">").strip()
    return re.sub(r"\s*<div\s*$", "", text) + "\n"


def fetch_statutes(client: httpx.Client) -> list[dict]:
    out_dir = CORPUS / "raw" / "insurance" / "statutes"
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for doc_id, title, url in STATUTES:
        path = out_dir / f"{doc_id}.txt"
        page = out_dir / f"{doc_id}.html"  # FindLaw may refuse scripts; a saved copy of the page also works
        if not page.exists():
            page.write_bytes(get(client, url).content)
            time.sleep(1)
        path.write_text(statute_text(page.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
        entries.append({"doc_id": doc_id, "doc_type": "statute", "title": title, "url": url,
                        "file": str(path.relative_to(ROOT)).replace("\\", "/"),
                        "sha256": sha256(path.read_bytes())})
    return entries


def synthetic_docs() -> list[dict]:
    return [{"doc_id": doc_id, "doc_type": "synthetic_policy", "title": title, "url": None,
             "file": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256(path.read_bytes())}
            for doc_id, title, path in SYNTHETIC]


def write_manifest(domain: str, docs: list[dict]) -> None:
    path = CORPUS / f"manifest_{domain}.json"
    path.write_text(json.dumps({"domain": domain, "documents": docs}, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{domain}: {len(docs)} documents -> {path.relative_to(ROOT)}")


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
            path.write_text(text, encoding="utf-8", newline="\n")
            time.sleep(1)  # be polite to fda.gov
        entries.append({
            "doc_id": f"wl-{slug}",
            "doc_type": "warning_letter",
            "set": tag,
            "title": html.unescape(re.sub(r"<[^>]+>", "", company_html)).strip(),
            "issued": re.sub(r"<[^>]+>", "", issued).strip(),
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
    ap.add_argument("--drug-letters", type=int, default=40)
    args = ap.parse_args(argv)
    limits = {"drug": args.drug_letters}

    with httpx.Client(headers={"User-Agent": UA}, timeout=120, follow_redirects=True) as client:
        docs = fetch_cfr(client)
        for tag, query, subject in LETTER_SETS:
            got = fetch_letters(client, tag, query, subject, limits[tag])
            print(f"{tag} letters: {len(got)}")
            docs.extend(got)
        write_manifest("fda_manufacturing", docs)
        write_manifest("insurance", fetch_flood(client) + fetch_statutes(client) + synthetic_docs())
    return 0


if __name__ == "__main__":
    sys.exit(main())
