"""Document metadata: identity, provenance, version, applicability and access.

Built from the corpus manifest (title, type, source URL and hash, issue date) and the domain file
(`metadata_defaults` per document type, `document_metadata` per document). Retrieval uses it to
decide which near-identical passages are interchangeable, and storage backends persist it.

`applies_to` says whom a document governs. Two passages are interchangeable evidence only when their
documents share jurisdiction, applicability and version. It defaults to the document's own id, so no
two documents are interchangeable unless the domain file says they are: the cautious default for
regulated text, where the same words in two policies or two states' laws can carry different rights.

`tenant` and `access_groups` describe who may read a document. Metadata alone is not authorization:
the PostgreSQL backend enforces them with row-level security, and the in-memory backend is
single-tenant (see rdagent/store).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path

from rdagent.domain import Domain, load_domain
from rdagent.ingest import CORPUS

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DocumentMeta:
    doc_id: str
    title: str
    doc_type: str
    jurisdiction: str = ""
    applies_to: str = ""
    version: str = ""
    effective_from: str | None = None  # ISO date
    source_url: str | None = None
    source_sha256: str | None = None
    tenant: str = "public"
    access_groups: tuple[str, ...] = field(default_factory=lambda: ("public",))

    def applicability(self) -> tuple[str, str, str]:
        """Passages from documents with the same key are interchangeable evidence."""
        return (self.jurisdiction, self.applies_to or self.doc_id, self.version)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["access_groups"] = list(self.access_groups)
        return d


def _iso(value: str | None) -> str | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"unrecognized date {value!r}")


def build_metadata(manifest: dict, domain: Domain) -> dict[str, DocumentMeta]:
    out: dict[str, DocumentMeta] = {}
    for doc in manifest["documents"]:
        doc_id = doc["doc_id"]
        fields = {**domain.metadata_defaults.get(doc["doc_type"], {}), **domain.document_metadata.get(doc_id, {})}
        groups = fields.pop("access_groups", ["public"])
        issued = _iso(doc.get("issued"))
        meta = DocumentMeta(
            doc_id=doc_id,
            title=doc["title"],
            doc_type=doc["doc_type"],
            jurisdiction=str(fields.get("jurisdiction", "")),
            applies_to=str(fields.get("applies_to", doc_id)),
            version=str(fields.get("version", f"issued {issued}" if issued else "")),
            effective_from=_iso(str(fields["effective_from"])) if fields.get("effective_from") else issued,
            source_url=doc.get("url"),
            source_sha256=doc.get("sha256"),
            tenant=str(fields.get("tenant", "public")),
            access_groups=tuple(groups),
        )
        out[doc_id] = meta
    return out


def load_metadata(domain_id: str) -> dict[str, DocumentMeta]:
    manifest = json.loads((CORPUS / f"manifest_{domain_id}.json").read_text(encoding="utf-8"))
    return build_metadata(manifest, load_domain(ROOT / "domains" / f"{domain_id}.yaml"))


def effective_on(meta: DocumentMeta, on: date) -> bool:
    return meta.effective_from is None or date.fromisoformat(meta.effective_from) <= on
