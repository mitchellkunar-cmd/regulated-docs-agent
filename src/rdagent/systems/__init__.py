"""Systems under test. Each implements rdagent.evals.system.AnswerSystem."""

from __future__ import annotations

import json
from pathlib import Path

from rdagent.domain import load_domain
from rdagent.ingest import CORPUS, load_passages

ROOT = Path(__file__).resolve().parents[3]
SYSTEMS = ["bm25-baseline", "structured"]


def build_system(name: str, domain: str):
    if name == "bm25-baseline":
        from rdagent.systems.bm25 import BM25Baseline

        return BM25Baseline(load_passages(domain))
    if name == "structured":
        from rdagent.systems.structured import StructuredRetrieval

        manifest = json.loads((CORPUS / f"manifest_{domain}.json").read_text(encoding="utf-8"))
        titles = {d["doc_id"]: d["title"] for d in manifest["documents"]}
        return StructuredRetrieval(load_passages(domain), load_domain(ROOT / "domains" / f"{domain}.yaml"), titles)
    raise KeyError(f"unknown system {name!r}; known: {SYSTEMS}")
