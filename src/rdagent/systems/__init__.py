"""Systems under test. Each implements rdagent.evals.system.AnswerSystem.

Original systems (each with its built-in extractive answer): bm25-baseline, structured, vector,
hybrid, hybrid-rerank. Composed systems are "<retriever>+<answerer>", for example structured+evidence;
see rdagent/systems/pipeline.py. Answerer options for experiments go in `options`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rdagent.domain import load_domain
from rdagent.ingest import CORPUS, load_passages

ROOT = Path(__file__).resolve().parents[3]
SYSTEMS = ["bm25-baseline", "structured", "vector", "hybrid", "hybrid-rerank"]
RETRIEVERS = ["structured", "vector", "hybrid", "hybrid-rerank", "oracle"]
ANSWERERS = ["evidence", "grounded"]


def _titles(domain: str) -> dict[str, str]:
    manifest = json.loads((CORPUS / f"manifest_{domain}.json").read_text(encoding="utf-8"))
    return {d["doc_id"]: d["title"] for d in manifest["documents"]}


def _structured(domain: str):
    from rdagent.systems.structured import StructuredRetrieval

    config = load_domain(ROOT / "domains" / f"{domain}.yaml")
    return StructuredRetrieval(load_passages(domain), config, _titles(domain)), config


def build_system(name: str, domain: str, options: dict[str, Any] | None = None):
    if "+" in name:
        return _pipeline(name, domain, options or {})
    if name == "bm25-baseline":
        from rdagent.systems.bm25 import BM25Baseline

        return BM25Baseline(load_passages(domain))
    if name in SYSTEMS:
        structured, config = _structured(domain)
        if name == "structured":
            return structured
        from rdagent.systems import semantic

        if name == "vector":
            return semantic.VectorRetrieval(structured, domain)
        cls = {"hybrid": semantic.HybridRetrieval, "hybrid-rerank": semantic.HybridRerank}[name]
        return cls(structured, domain, config.preferred_documents)
    raise KeyError(f"unknown system {name!r}; known: {SYSTEMS} or <retriever>+<answerer> with "
                   f"retrievers {RETRIEVERS} and answerers {ANSWERERS}")


def _pipeline(name: str, domain: str, options: dict[str, Any]):
    from rdagent.answer.references import ReferenceResolver
    from rdagent.systems.pipeline import OracleRetrieval, Pipeline

    retriever_name, _, answerer_name = name.partition("+")
    answerer_name = answerer_name.split("(")[0]  # "evidence(no-refs)" names a variant of "evidence"
    structured, config = _structured(domain)
    if retriever_name == "oracle":
        retriever = OracleRetrieval(structured, domain, options.pop("distractors", True))
    elif retriever_name == "structured":
        retriever = structured
    elif retriever_name in RETRIEVERS:
        retriever = build_system(retriever_name, domain)
    else:
        raise KeyError(f"unknown retriever {retriever_name!r}; known: {RETRIEVERS}")
    resolver = ReferenceResolver(structured.passages, config, _titles(domain))
    if answerer_name == "evidence":
        from rdagent.answer.extractive import EvidenceAnswerer

        answerer = EvidenceAnswerer(resolver, **options)
    elif answerer_name == "grounded":
        from rdagent.answer.grounded import build_grounded

        answerer = build_grounded(resolver, structured.by_id, **options)
    else:
        raise KeyError(f"unknown answerer {answerer_name!r}; known: {ANSWERERS}")
    return Pipeline(name, retriever, answerer)
