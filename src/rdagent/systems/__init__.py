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


# Retriever options (experiments): which go to the structured retriever, which to the semantic ones.
STRUCTURED_OPTIONS = {"max_per_doc", "allocate", "neighbors", "prefilter"}
SEMANTIC_OPTIONS = {"embedder", "windows", "aggregate", "dedupe", "vector_prefilter"}


def _split(retriever_options: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    unknown = set(retriever_options) - STRUCTURED_OPTIONS - SEMANTIC_OPTIONS
    if unknown:
        raise KeyError(f"unknown retriever options {sorted(unknown)}")
    structured = {k: v for k, v in retriever_options.items() if k in STRUCTURED_OPTIONS}
    semantic = {k: v for k, v in retriever_options.items() if k in SEMANTIC_OPTIONS}
    if "vector_prefilter" in semantic:
        semantic["prefilter"] = semantic.pop("vector_prefilter")
    return structured, semantic


def _structured(domain: str, **options: Any):
    from rdagent.systems.structured import StructuredRetrieval

    config = load_domain(ROOT / "domains" / f"{domain}.yaml")
    return StructuredRetrieval(load_passages(domain), config, _titles(domain), **options), config


def build_system(name: str, domain: str, options: dict[str, Any] | None = None):
    """A system by name. `options` may hold "retriever": {...} (see STRUCTURED_OPTIONS and
    SEMANTIC_OPTIONS); for "<retriever>+<answerer>" names the other keys go to the answerer."""
    if "+" in name:
        return _pipeline(name, domain, dict(options or {}))
    struct_opts, sem_opts = _split(dict((options or {}).get("retriever", {})))
    if name == "bm25-baseline":
        from rdagent.systems.bm25 import BM25Baseline

        return BM25Baseline(load_passages(domain))
    if name in SYSTEMS:
        structured, config = _structured(domain, **struct_opts)
        if name == "structured":
            if sem_opts:
                raise KeyError(f"structured retrieval takes no semantic options: {sorted(sem_opts)}")
            return structured
        from rdagent.systems import semantic

        if name == "vector":
            sem_opts.pop("dedupe", None), sem_opts.pop("prefilter", None)
            return semantic.VectorRetrieval(structured, domain, **sem_opts)
        cls = {"hybrid": semantic.HybridRetrieval, "hybrid-rerank": semantic.HybridRerank}[name]
        return cls(structured, domain, config.preferred_documents, **sem_opts)
    raise KeyError(f"unknown system {name!r}; known: {SYSTEMS} or <retriever>+<answerer> with "
                   f"retrievers {RETRIEVERS} and answerers {ANSWERERS}")


def _pipeline(name: str, domain: str, options: dict[str, Any]):
    from rdagent.answer.references import ReferenceResolver
    from rdagent.systems.pipeline import OracleRetrieval, Pipeline

    retriever_name, _, answerer_name = name.partition("+")
    answerer_name = answerer_name.split("(")[0]  # "evidence(no-refs)" names a variant of "evidence"
    retriever_options = options.pop("retriever", {})
    retriever_name = retriever_name.split("(")[0]  # "hybrid(no-dedupe)" names a variant of "hybrid"
    structured, config = _structured(domain, **_split(dict(retriever_options))[0])
    if retriever_name == "oracle":
        retriever = OracleRetrieval(structured, domain, options.pop("distractors", True))
    elif retriever_name == "structured":
        retriever = structured
    elif retriever_name in RETRIEVERS:
        retriever = build_system(retriever_name, domain, {"retriever": retriever_options})
    else:
        raise KeyError(f"unknown retriever {retriever_name!r}; known: {RETRIEVERS}")
    resolver = ReferenceResolver(structured.passages, config, _titles(domain))
    if answerer_name == "evidence":
        from rdagent.answer.extractive import EvidenceAnswerer

        answerer = EvidenceAnswerer(resolver, **options)
    elif answerer_name == "grounded":
        from rdagent.answer.grounded import build_grounded
        from rdagent.metadata import load_metadata

        answerer = build_grounded(resolver, structured.by_id, documents=load_metadata(domain), **options)
    else:
        raise KeyError(f"unknown answerer {answerer_name!r}; known: {ANSWERERS}")
    return Pipeline(name, retriever, answerer)
