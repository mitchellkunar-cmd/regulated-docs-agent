"""Semantic retrieval: local embeddings, hybrid ranking and a cross-encoder reranker.

Three systems, each built on the one before:

- `vector`: passages are split into overlapping windows of about 160 words, each window carrying
  its passage's heading so it keeps its context. A question is embedded and each passage scores the
  best cosine similarity of any of its windows.
- `hybrid`: the structured keyword ranking and the vector ranking are merged with reciprocal rank
  fusion (each list contributes 1 / (60 + rank)). Section lookup, document routing and the
  per-document cap from the structured system still apply.
- `hybrid-rerank`: the top hybrid candidates are re-scored by a cross-encoder, which reads the
  question and the passage together, and reordered.

Models run locally on CPU through fastembed (ONNX), so there is no API key and no per-query cost.
The models download once to RDA_MODEL_CACHE (default ~/.cache/rdagent/models). Passage embeddings
are cached under .cache/ keyed by the passages file's hash, so a changed corpus is re-embedded.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np

from rdagent.evals.system import Answer
from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord
from rdagent.systems.structured import StructuredRetrieval, _results

ROOT = Path(__file__).resolve().parents[3]
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
WINDOW, STRIDE = 160, 120


def model_cache() -> str:
    return os.environ.get("RDA_MODEL_CACHE", str(Path.home() / ".cache" / "rdagent" / "models"))


def windows(p: PassageRecord) -> list[str]:
    """Overlapping word windows, each prefixed with the passage's heading line."""
    heading, _, body = p.text.partition("\n")
    words = body.split()
    if len(words) <= WINDOW:
        return [p.text]
    return [f"{heading}\n{' '.join(words[i:i + WINDOW])}" for i in range(0, len(words) - WINDOW + STRIDE, STRIDE)]


class EmbeddingIndex:
    """Window embeddings for every passage, with the window-to-passage mapping."""

    def __init__(self, passages: list[PassageRecord], domain: str) -> None:
        from fastembed import TextEmbedding

        self.model = TextEmbedding(EMBED_MODEL, cache_dir=model_cache())
        self.windows: list[str] = []
        owner: list[int] = []
        for i, p in enumerate(passages):
            for w in windows(p):
                self.windows.append(w)
                owner.append(i)
        self.owner = np.array(owner)
        self.n_passages = len(passages)
        digest = hashlib.sha256("\x00".join(self.windows).encode("utf-8")).hexdigest()[:16]
        cache = ROOT / ".cache" / "embeddings" / f"{domain}-{EMBED_MODEL.replace('/', '_')}-{digest}.npy"
        if cache.exists():
            self.vectors = np.load(cache)
        else:
            self.vectors = _normalize(np.array(list(self.model.embed(self.windows, batch_size=64)), dtype=np.float32))
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.vectors)

        # One vector per passage (the mean of its windows), used to spot near-duplicate passages.
        sums = np.zeros((self.n_passages, self.vectors.shape[1]), dtype=np.float32)
        np.add.at(sums, self.owner, self.vectors)
        self.passage_vectors = _normalize(sums)

    def passage_scores(self, question: str) -> np.ndarray:
        q = _normalize(np.array(list(self.model.query_embed([question])), dtype=np.float32))[0]
        sims = self.vectors @ q
        best = np.full(self.n_passages, -1.0, dtype=np.float32)
        np.maximum.at(best, self.owner, sims)
        return best


def _normalize(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


DUPLICATE_SIMILARITY = 0.95


def dedupe(ranked: list[int], index: EmbeddingIndex, passages: list[PassageRecord], routed: set[str],
           depth: int = 50) -> list[int]:
    """Collapse near-identical passages from different documents (the same clause in three versions
    of a policy form) to one, keeping the copy from a document the question named, if any, at the
    position of the best-ranked copy. Only the top `depth` are examined."""
    head, tail = ranked[:depth], ranked[depth:]
    vecs = index.passage_vectors
    out: list[int] = []
    used: set[int] = set()
    for i in head:
        if i in used:
            continue
        group = [j for j in head if j not in used and
                 (j == i or (passages[j].doc_id != passages[i].doc_id and float(vecs[i] @ vecs[j]) >= DUPLICATE_SIMILARITY))]
        used.update(group)
        keep = next((j for j in group if passages[j].doc_id in routed), i)
        out.append(keep)
    return out + [i for i in tail if i not in used]


def _order(scores: np.ndarray, passages: list[PassageRecord]) -> list[int]:
    """Indices best first; ties broken by passage id so runs are repeatable."""
    return sorted(range(len(passages)), key=lambda i: (-float(scores[i]), passages[i].passage_id))


class VectorRetrieval:
    name = "vector"

    def __init__(self, structured: StructuredRetrieval, domain: str) -> None:
        self.s = structured
        self.index = EmbeddingIndex(structured.passages, domain)

    def config(self) -> dict[str, Any]:
        return {"embedding_model": EMBED_MODEL, "window": WINDOW, "stride": STRIDE, "k": self.s.k,
                "cite": self.s.cite, "min_overlap": self.s.min_overlap, "model": "none",
                "windows": len(self.index.windows)}

    def answer(self, question: str, tracer: Tracer) -> Answer:
        with tracer.span("retrieve", strategy="vector", embedding_model=EMBED_MODEL) as span:
            scores = self.index.passage_scores(question)
            ranked = _order(scores, self.s.passages)[: self.s.k]
            out = [(self.s.passages[i], float(scores[i])) for i in ranked]
            span.set(results=_results(out))
        return self.s.extractive_answer(question, out, tracer)


class HybridRetrieval:
    name = "hybrid"
    rrf_k = 60
    depth = 100  # how far down each list counts toward the fused score

    def __init__(self, structured: StructuredRetrieval, domain: str) -> None:
        self.s = structured
        self.index = EmbeddingIndex(structured.passages, domain)

    def config(self) -> dict[str, Any]:
        return {"structured": self.s.config(), "embedding_model": EMBED_MODEL, "window": WINDOW,
                "stride": STRIDE, "rrf_k": self.rrf_k, "depth": self.depth,
                "duplicate_similarity": DUPLICATE_SIMILARITY, "model": "none"}

    def fused(self, question: str) -> tuple[list[str], set[str], list[int], list[float]]:
        cited, routed, kw_ranked, _ = self.s.keyword_ranking(question)
        vec_ranked = _order(self.index.passage_scores(question), self.s.passages)
        fused = np.zeros(len(self.s.passages))
        for ranking in (kw_ranked, vec_ranked):
            for rank, i in enumerate(ranking[: self.depth]):
                fused[i] += 1.0 / (self.rrf_k + rank + 1)
        return cited, routed, _order(fused, self.s.passages), [float(x) for x in fused]

    def answer(self, question: str, tracer: Tracer) -> Answer:
        with tracer.span("retrieve", strategy="hybrid", embedding_model=EMBED_MODEL) as span:
            cited, routed, ranked, scores = self.fused(question)
            ranked = dedupe(ranked, self.index, self.s.passages, routed)
            out = self.s.select(ranked, scores, cited, routed)
            span.set(cited_sections=cited, routed_documents=sorted(routed), results=_results(out))
        return self.s.extractive_answer(question, out, tracer)


class HybridRerank(HybridRetrieval):
    name = "hybrid-rerank"
    candidates = 20

    def __init__(self, structured: StructuredRetrieval, domain: str) -> None:
        super().__init__(structured, domain)
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.reranker = TextCrossEncoder(RERANK_MODEL, cache_dir=model_cache())

    def config(self) -> dict[str, Any]:
        return {**super().config(), "rerank_model": RERANK_MODEL, "candidates": self.candidates}

    def answer(self, question: str, tracer: Tracer) -> Answer:
        with tracer.span("retrieve", strategy="hybrid-rerank", embedding_model=EMBED_MODEL,
                         rerank_model=RERANK_MODEL) as span:
            cited, routed, ranked, _ = self.fused(question)
            ranked = dedupe(ranked, self.index, self.s.passages, routed)
            pool = ranked[: self.candidates]
            # A passage scores its best window, so long sections aren't judged on their first lines only.
            texts, owners = [], []
            for i in pool:
                for w in windows(self.s.passages[i]):
                    texts.append(w)
                    owners.append(i)
            raw = list(self.reranker.rerank(question, texts, batch_size=32))
            best: dict[int, float] = {}
            for i, score in zip(owners, raw, strict=True):
                best[i] = max(best.get(i, float("-inf")), float(score))
            reranked = sorted(pool, key=lambda i: (-best[i], self.s.passages[i].passage_id))
            scores = [best.get(i, float("-inf")) for i in range(len(self.s.passages))]
            out = self.s.select(reranked + ranked[self.candidates:], scores, cited, routed)
            span.set(cited_sections=cited, routed_documents=sorted(routed), pairs_scored=len(texts),
                     results=_results(out))
        return self.s.extractive_answer(question, out, tracer)
