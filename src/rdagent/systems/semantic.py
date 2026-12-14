"""Semantic retrieval: local embeddings, hybrid ranking and a cross-encoder reranker.

Three systems, each built on the one before:

- `vector`: passages are split into overlapping windows of about 160 words, each window carrying
  its passage's heading so it keeps its context. A question is embedded and each passage scores the
  best cosine similarity of any of its windows.
- `hybrid`: the structured keyword ranking and the vector ranking are merged with reciprocal rank
  fusion (each list contributes 1 / (60 + rank)). Near-duplicate passages from different documents
  are then collapsed to one copy, and section lookup, document routing and the per-document cap
  from the structured system still apply.
- `hybrid-rerank`: the top hybrid candidates are re-scored by a cross-encoder, which reads the
  question and the passage together, and reordered.

Models run locally on CPU through fastembed (ONNX), so there is no API key and no per-query cost.
The models download once to RDA_MODEL_CACHE (default ~/.cache/rdagent/models). Window embeddings
are cached under .cache/embeddings, keyed by the model, the fastembed version and the exact window
texts, so a changed corpus, window size or library version is re-embedded.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import defaultdict
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from rdagent.evals.system import Answer
from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord
from rdagent.retrieval import Retrieval
from rdagent.systems.structured import RETRIEVED_DEPTH, StructuredRetrieval, _results

ROOT = Path(__file__).resolve().parents[3]
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
WINDOW, STRIDE = 160, 120


def model_cache() -> str:
    return os.environ.get("RDA_MODEL_CACHE", str(Path.home() / ".cache" / "rdagent" / "models"))


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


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
        key = "\x00".join([EMBED_MODEL, _version("fastembed"), *self.windows])
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        cache = ROOT / ".cache" / "embeddings" / f"{domain}-{EMBED_MODEL.replace('/', '_')}-{digest}.npy"
        if cache.exists():
            self.vectors = np.load(cache)
        else:
            self.vectors = _normalize(np.array(list(self.model.embed(self.windows, batch_size=64)), dtype=np.float32))
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.name + ".tmp.npy")
            np.save(tmp, self.vectors)
            os.replace(tmp, cache)  # a run interrupted mid-write never leaves a half-written cache behind
        if self.vectors.shape[0] != len(self.windows):
            raise ValueError(f"{cache.name} holds {self.vectors.shape[0]} vectors for {len(self.windows)} windows")

    def passage_scores(self, question: str) -> np.ndarray:
        q = _normalize(np.array(list(self.model.query_embed([question])), dtype=np.float32))[0]
        sims = self.vectors @ q
        best = np.full(self.n_passages, -1.0, dtype=np.float32)
        np.maximum.at(best, self.owner, sims)
        return best


def _normalize(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


# -- near-duplicates ------------------------------------------------------------------------------

SHINGLE = 5  # words per phrase
DUPLICATE_JACCARD = 0.8  # share of distinct 5-word phrases two passages must have in common
COMMON_PHRASE = 40  # phrases in more passages than this are boilerplate and don't nominate pairs


def _phrases(p: PassageRecord) -> set[str]:
    words = re.findall(r"[a-z0-9]+", p.text.partition("\n")[2].lower())
    return {" ".join(words[i:i + SHINGLE]) for i in range(max(1, len(words) - SHINGLE + 1))}


class NearDuplicates:
    """Pairs of passages from different documents whose text is nearly the same: the same clause in
    several versions of a policy form, or the same boilerplate paragraph in several letters.

    Measured on the text itself (Jaccard similarity of 5-word phrases), not on embeddings, because
    embeddings also rate passages that merely sound alike as close: two different firms' violations
    of the same regulation, or the New York and California versions of a clause with different
    deadlines (those share 60-70% of their phrases and stay separate).
    """

    def __init__(self, passages: list[PassageRecord], threshold: float = DUPLICATE_JACCARD) -> None:
        self.threshold = threshold
        phrases = [_phrases(p) for p in passages]
        postings: dict[str, list[int]] = defaultdict(list)
        for i, ph in enumerate(phrases):
            for g in ph:
                postings[g].append(i)
        candidates: set[tuple[int, int]] = set()
        for ids in postings.values():
            if len(ids) > COMMON_PHRASE:
                continue
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    if passages[ids[a]].doc_id != passages[ids[b]].doc_id:
                        candidates.add((ids[a], ids[b]))
        self.similarity: dict[int, dict[int, float]] = defaultdict(dict)
        for a, b in sorted(candidates):
            j = len(phrases[a] & phrases[b]) / len(phrases[a] | phrases[b])
            if j >= threshold:
                self.similarity[a][b] = self.similarity[b][a] = j

    def of(self, i: int) -> dict[int, float]:
        return self.similarity.get(i, {})


def dedupe(ranked: list[int], dups: NearDuplicates, passages: list[PassageRecord], routed: set[str],
           preferred: list[str] = (), depth: int = 50) -> list[int]:
    """Collapse each passage and its near-duplicates in other documents to one copy, placed where the
    best-ranked copy was. The copy kept is, in order: one from a document the question named, one from
    a document the domain marks as preferred, or the best-ranked one. A group takes at most one
    passage per document, so two different passages of one document are never merged with each other.
    Only the top `depth` are examined; the rest keep their order."""
    head, tail = ranked[:depth], ranked[depth:]
    rank = {i: r for r, i in enumerate(head)}
    out: list[int] = []
    used: set[int] = set()
    for i in head:
        if i in used:
            continue
        group = [i]
        taken = {passages[i].doc_id}
        # Most similar first, so each other document contributes its closest copy.
        for j, _ in sorted(dups.of(i).items(), key=lambda kv: (-kv[1], passages[kv[0]].passage_id)):
            if j in rank and j not in used and passages[j].doc_id not in taken:
                group.append(j)
                taken.add(passages[j].doc_id)
        used.update(group)

        def preference(j: int) -> tuple[int, int, int]:
            doc = passages[j].doc_id
            return (0 if doc in routed else 1, 0 if doc in preferred else 1, rank[j])

        out.append(min(group, key=preference))
    return out + [i for i in tail if i not in used]


def _order(scores: np.ndarray, passages: list[PassageRecord]) -> list[int]:
    """Indices best first; ties broken by passage id so runs are repeatable."""
    return sorted(range(len(passages)), key=lambda i: (-float(scores[i]), passages[i].passage_id))


def rrf(rankings: list[list[int]], n: int, k: int, depth: int) -> np.ndarray:
    """Reciprocal rank fusion: each ranking adds 1 / (k + rank) for its top `depth` entries (rank from 1)."""
    fused = np.zeros(n)
    for ranking in rankings:
        for rank, i in enumerate(ranking[:depth], start=1):
            fused[i] += 1.0 / (k + rank)
    return fused


def environment() -> dict[str, str]:
    return {"fastembed": _version("fastembed"), "onnxruntime": _version("onnxruntime"), "numpy": _version("numpy")}


# -- systems --------------------------------------------------------------------------------------

class VectorRetrieval:
    name = "vector"

    def __init__(self, structured: StructuredRetrieval, domain: str) -> None:
        self.s = structured
        self.index = EmbeddingIndex(structured.passages, domain)

    def config(self) -> dict[str, Any]:
        return {"embedding_model": EMBED_MODEL, "window": WINDOW, "stride": STRIDE, "k": self.s.k,
                "cite": self.s.cite, "min_overlap": self.s.min_overlap, "model": "none",
                "windows": len(self.index.windows), "libraries": environment()}

    def retrieval(self, question: str, tracer: Tracer) -> Retrieval:
        with tracer.span("retrieve", strategy="vector", embedding_model=EMBED_MODEL) as span:
            scores = self.index.passage_scores(question)
            ranked = _order(scores, self.s.passages)[:RETRIEVED_DEPTH]
            out = [(self.s.passages[i], float(scores[i])) for i in ranked]
            span.set(results=_results(out))
        return Retrieval(out)

    def answer(self, question: str, tracer: Tracer) -> Answer:
        return self.s.extractive_answer(question, self.retrieval(question, tracer).results, tracer)


class HybridRetrieval:
    name = "hybrid"
    rrf_k = 60
    depth = 100  # how far down each list counts toward the fused score
    dedupe_depth = 50  # how far down the fused ranking near-duplicates are collapsed

    def __init__(self, structured: StructuredRetrieval, domain: str, preferred: list[str] = ()) -> None:
        self.s = structured
        self.index = EmbeddingIndex(structured.passages, domain)
        self.dups = NearDuplicates(structured.passages)
        self.preferred = list(preferred)

    def config(self) -> dict[str, Any]:
        return {"structured": self.s.config(), "embedding_model": EMBED_MODEL, "window": WINDOW,
                "stride": STRIDE, "rrf_k": self.rrf_k, "depth": self.depth,
                "duplicates": {"measure": "jaccard of word 5-grams", "threshold": DUPLICATE_JACCARD,
                               "common_phrase_cutoff": COMMON_PHRASE, "depth": self.dedupe_depth,
                               "preferred_documents": self.preferred},
                "model": "none", "libraries": environment()}

    def fused(self, question: str) -> tuple[list[str], set[str], list[int], list[float]]:
        cited, routed, kw_ranked, _ = self.s.keyword_ranking(question)
        vec_ranked = _order(self.index.passage_scores(question), self.s.passages)
        fused = rrf([kw_ranked, vec_ranked], len(self.s.passages), self.rrf_k, self.depth)
        ranked = _order(fused, self.s.passages)
        ranked = dedupe(ranked, self.dups, self.s.passages, routed, self.preferred, self.dedupe_depth)
        return cited, routed, ranked, [float(x) for x in fused]

    def retrieval(self, question: str, tracer: Tracer) -> Retrieval:
        with tracer.span("retrieve", strategy="hybrid", embedding_model=EMBED_MODEL) as span:
            cited, routed, ranked, scores = self.fused(question)
            out = self.s.select(ranked, scores, cited, routed, RETRIEVED_DEPTH)
            span.set(cited_sections=cited, routed_documents=sorted(routed), results=_results(out))
        return Retrieval(out, cited, routed, self.s.query_terms(question))

    def answer(self, question: str, tracer: Tracer) -> Answer:
        return self.s.extractive_answer(question, self.retrieval(question, tracer).results, tracer)


class HybridRerank(HybridRetrieval):
    name = "hybrid-rerank"
    candidates = 20

    def __init__(self, structured: StructuredRetrieval, domain: str, preferred: list[str] = ()) -> None:
        super().__init__(structured, domain, preferred)
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.reranker = TextCrossEncoder(RERANK_MODEL, cache_dir=model_cache())

    def config(self) -> dict[str, Any]:
        return {**super().config(), "rerank_model": RERANK_MODEL, "candidates": self.candidates}

    def retrieval(self, question: str, tracer: Tracer) -> Retrieval:
        with tracer.span("retrieve", strategy="hybrid-rerank", embedding_model=EMBED_MODEL,
                         rerank_model=RERANK_MODEL) as span:
            cited, routed, ranked, _ = self.fused(question)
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
            # Passages outside the pool weren't reranked; they keep their fused order behind the pool.
            scores = [best.get(i, float("-inf")) for i in range(len(self.s.passages))]
            out = self.s.select(reranked + ranked[self.candidates:], scores, cited, routed, RETRIEVED_DEPTH)
            span.set(cited_sections=cited, routed_documents=sorted(routed), pairs_scored=len(texts),
                     results=_results(out))
        return Retrieval(out, cited, routed, self.s.query_terms(question))
