"""Systems under test. Each implements rdagent.evals.system.AnswerSystem."""

from __future__ import annotations

import json
from pathlib import Path

from rdagent.domain import load_domain
from rdagent.ingest import CORPUS, load_passages

ROOT = Path(__file__).resolve().parents[3]
SYSTEMS = ["bm25-baseline", "structured", "vector", "hybrid", "hybrid-rerank"]


def build_system(name: str, domain: str):
    if name == "bm25-baseline":
        from rdagent.systems.bm25 import BM25Baseline

        return BM25Baseline(load_passages(domain))
    if name in SYSTEMS:
        from rdagent.systems.structured import StructuredRetrieval

        manifest = json.loads((CORPUS / f"manifest_{domain}.json").read_text(encoding="utf-8"))
        titles = {d["doc_id"]: d["title"] for d in manifest["documents"]}
        config = load_domain(ROOT / "domains" / f"{domain}.yaml")
        structured = StructuredRetrieval(load_passages(domain), config, titles)
        if name == "structured":
            return structured
        from rdagent.systems import semantic

        if name == "vector":
            return semantic.VectorRetrieval(structured, domain)
        cls = {"hybrid": semantic.HybridRetrieval, "hybrid-rerank": semantic.HybridRerank}[name]
        return cls(structured, domain, config.preferred_documents)
    raise KeyError(f"unknown system {name!r}; known: {SYSTEMS}")
