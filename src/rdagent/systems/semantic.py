"""Semantic retrieval: local embeddings, hybrid ranking and a cross-encoder reranker.

Three systems, each built on the one before:

- `vector`: passages are split into overlapping windows of about 160 words, each window carrying
  its passage's heading so it keeps its context. A question is embedded and each passage scores the
  best cosine similarity of any of its windows (the window is the child, the section the parent).
- `hybrid`: the structured keyword ranking and the vector ranking are merged with reciprocal rank
  fusion (each list contributes 1 / (60 + rank)). Near-duplicate passages from different documents
  are then collapsed to one copy, and section lookup, document routing and the per-document cap
  from the structured system still apply.
- `hybrid-rerank`: the top hybrid candidates are re-scored by a cross-encoder, which reads the
  question and the passage together, and reordered.

Models run locally on CPU through fastembed (ONNX), so there is no API key and no per-query cost.
Models and the embedding cache are described in rdagent/retrieval/embeddings.py.

Experiment switches (all off by default, so the defaults reproduce the released systems exactly):
`embedder`, `windows` (size, stride, context), `aggregate` (max or top2), `prefilter` (restrict the
vector ranking, or both rankings, to the documents the question names before fusion; or "boost": put
the named documents' passages first without dropping the rest), and `dedupe`
(cross-doc as released, off, same-doc, or applicability: collapse only documents whose metadata says
they govern the same thing). Selection switches (cap, allocation, neighbors) live on the structured
retriever, since every retriever's results go through its `select`.
"""

from __future__ import annotations

import os
import re
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from itertools import chain, islice
from typing import Any

import numpy as np

from rdagent.evals.system import Answer
from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord
from rdagent.retrieval import Retrieval
from rdagent.retrieval.embeddings import (
    DEFAULT_EMBEDDER,
    DEFAULT_WINDOWS,
    EMBEDDERS,
    ROOT,
    Embedder,
    EmbedderSpec,
    EmbeddingStore,
    WindowConfig,
    context_line,
    describe,
    model_cache,
    text_key,
    version,
)
from rdagent.retrieval.embeddings import windows as _windows
from rdagent.retrieval.glossary import Glossary
from rdagent.retrieval.ranking import LazyList, ranking
from rdagent.systems.structured import RETRIEVED_DEPTH, StructuredRetrieval, _results

EMBED_MODEL = EMBEDDERS[DEFAULT_EMBEDDER].model
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
# This ONNX mirror publishes no license (no tag, no license file); it is a conversion of the Apache-2.0
# cross-encoder/ms-marco-MiniLM-L-6-v2. Reranking was rejected (docs/ARCHITECTURE_DECISION.md), so the
# model is not part of any supported path: it is kept only to reproduce the historical experiments, and
# is downloaded only when this opt-in is set.
RERANK_OPT_IN = "RDA_ALLOW_UNVERIFIED_MODEL_LICENSES"


def require_rerank_opt_in() -> None:
    """Refuse to load the reranker unless the user has opted in to a model whose license is unverified."""
    if os.environ.get(RERANK_OPT_IN) != "1":
        raise RuntimeError(
            f"hybrid-rerank uses {RERANK_MODEL}, whose license is not stated by its publisher. It is an "
            f"experimental, rejected configuration and not supported. To reproduce the historical "
            f"experiments, review the license yourself and set {RERANK_OPT_IN}=1.")
WINDOW, STRIDE = DEFAULT_WINDOWS.window, DEFAULT_WINDOWS.stride


def windows(p: PassageRecord, cfg: WindowConfig = DEFAULT_WINDOWS, context: str = "",
            glossary: Glossary | None = None) -> list[str]:
    return _windows(p, cfg, context, glossary)


class EmbeddingIndex:
    """Window embeddings for every passage, with the window-to-passage mapping."""

    def __init__(self, passages: list[PassageRecord], domain: str, spec: EmbedderSpec | None = None,
                 cfg: WindowConfig = DEFAULT_WINDOWS, titles: dict[str, str] | None = None,
                 meta: dict | None = None, aggregate: str = "max") -> None:
        self.spec = spec or EMBEDDERS[DEFAULT_EMBEDDER]
        self.cfg, self.aggregate = cfg, aggregate
        if aggregate not in ("max", "top2"):
            raise ValueError(f"unknown aggregate {aggregate!r}")
        self.embedder = Embedder(self.spec)
        self.store = EmbeddingStore(self.spec)
        self.windows: list[str] = []
        owner: list[int] = []
        glossary = Glossary(passages) if cfg.context.endswith("+defs") else None
        for i, p in enumerate(passages):
            ctx = context_line(cfg, (titles or {}).get(p.doc_id, ""),
                               (meta or {}).get(p.doc_id).to_dict() if meta and p.doc_id in meta else None)
            for w in windows(p, cfg, ctx, glossary):
                self.windows.append(w)
                owner.append(i)
        self.owner = np.array(owner)
        self.n_passages = len(passages)
        # Windows are produced passage by passage, so each passage's windows are one contiguous run.
        self.starts = np.flatnonzero(np.r_[True, self.owner[1:] != self.owner[:-1]])
        if len(self.starts) != self.n_passages:
            raise ValueError("every passage must have at least one window")
        self._import_legacy(domain)
        t = time.perf_counter()
        self.vectors = self.store.get(self.windows, self.embedder)
        self.embedded = self.store.embedded_last
        self.embed_seconds = time.perf_counter() - t
        _ = self.embedder.model  # load now, so the first question's latency isn't the model load

    def _import_legacy(self, domain: str) -> None:
        """Adopt vectors from the earlier whole-corpus cache file, if it matches these exact windows,
        so upgrading doesn't re-embed (or change) anything."""
        if self.spec.key != DEFAULT_EMBEDDER or all(text_key(w) in self.store.row for w in self.windows):
            return
        import hashlib

        key = "\x00".join([self.spec.model, version("fastembed"), *self.windows])
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        path = ROOT / ".cache" / "embeddings" / f"{domain}-{self.spec.model.replace('/', '_')}-{digest}.npy"
        if path.exists():
            vectors = np.load(path)
            if vectors.shape[0] == len(self.windows):
                self.store.add(self.windows, vectors)

    def window_sims(self, question: str) -> np.ndarray:
        return self.vectors @ self.embedder.query(question)

    def passage_scores(self, question: str) -> np.ndarray:
        sims = self.window_sims(question)
        if self.aggregate == "max":
            # Same values as np.maximum.at over a -1 start, in one vectorized pass.
            return np.maximum(np.maximum.reduceat(sims, self.starts), np.float32(-1.0))
        # top2: the mean of a passage's two best windows (its best, if it has one window), rewarding
        # sections that match in more than one place.
        order = np.lexsort((-sims, self.owner))
        ranked = sims[order]
        first = ranked[self.starts]
        counts = np.diff(np.r_[self.starts, len(sims)])
        second = np.where(counts > 1, ranked[np.minimum(self.starts + 1, len(sims) - 1)], first)
        return ((first + second) / 2).astype(np.float32)

    def info(self) -> dict[str, Any]:
        return {**describe(self.spec, self.cfg), "aggregate": self.aggregate, "windows_n": len(self.windows),
                "vector_bytes": int(self.vectors.nbytes), "embedded_now": self.embedded,
                "embed_seconds": round(self.embed_seconds, 2)}


# -- near-duplicates ------------------------------------------------------------------------------

SHINGLE = 5  # words per phrase
DUPLICATE_JACCARD = 0.8  # share of distinct 5-word phrases two passages must have in common
COMMON_PHRASE = 40  # phrases in more passages than this are boilerplate and don't nominate pairs
DEDUPE_MODES = ("cross-doc", "off", "same-doc", "applicability")


def _phrases(p: PassageRecord) -> set[str]:
    words = re.findall(r"[a-z0-9]+", p.text.partition("\n")[2].lower())
    return {" ".join(words[i:i + SHINGLE]) for i in range(max(1, len(words) - SHINGLE + 1))}


def pair_rule(mode: str, passages: list[PassageRecord], meta: dict | None = None) -> Callable[[int, int], bool]:
    """Which pairs of passages may be merged as duplicates, per dedupe mode."""
    if mode == "cross-doc":
        return lambda a, b: passages[a].doc_id != passages[b].doc_id
    if mode == "same-doc":
        return lambda a, b: passages[a].doc_id == passages[b].doc_id
    if mode == "applicability":
        if not meta:
            raise ValueError("applicability dedupe needs document metadata")

        def same_scope(a: int, b: int) -> bool:
            da, db = passages[a].doc_id, passages[b].doc_id
            return da != db and meta[da].applicability() == meta[db].applicability()

        return same_scope
    raise ValueError(f"unknown dedupe mode {mode!r}; known: {DEDUPE_MODES}")


class NearDuplicates:
    """Pairs of passages whose text is nearly the same: the same clause in several versions of a
    policy form, or the same boilerplate paragraph in several letters. Which pairs count is set by
    `pair` (by default: passages of different documents, as released).

    Measured on the text itself (Jaccard similarity of 5-word phrases), not on embeddings, because
    embeddings also rate passages that merely sound alike as close: two different firms' violations
    of the same regulation, or the New York and California versions of a clause with different
    deadlines (those share 60-70% of their phrases and stay separate).
    """

    def __init__(self, passages: list[PassageRecord], threshold: float = DUPLICATE_JACCARD,
                 pair: Callable[[int, int], bool] | None = None) -> None:
        self.threshold = threshold
        pair = pair or pair_rule("cross-doc", passages)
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
                    if pair(ids[a], ids[b]):
                        candidates.add((ids[a], ids[b]))
        self.similarity: dict[int, dict[int, float]] = defaultdict(dict)
        for a, b in sorted(candidates):
            j = len(phrases[a] & phrases[b]) / len(phrases[a] | phrases[b])
            if j >= threshold:
                self.similarity[a][b] = self.similarity[b][a] = j

    def of(self, i: int) -> dict[int, float]:
        return self.similarity.get(i, {})

    def pairs(self) -> int:
        return sum(len(v) for v in self.similarity.values()) // 2


def dedupe(ranked: Sequence[int], dups: NearDuplicates, passages: list[PassageRecord], routed: set[str],
           preferred: Sequence[str] = (), depth: int = 50, one_per_doc: bool = True,
           lazy: bool = False) -> list[int] | LazyList:
    """Collapse each passage and its near-duplicates to one copy, placed where the best-ranked copy
    was. The copy kept is, in order: one from a document the question named, one from a document the
    domain marks as preferred, or the best-ranked one. With `one_per_doc` (cross-document modes) a group
    takes at most one passage per document, so two different passages of one document are never
    merged with each other. Only the top `depth` are examined; the rest keep their order."""
    head = list(ranked[:depth])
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
            if j in rank and j not in used and (not one_per_doc or passages[j].doc_id not in taken):
                group.append(j)
                taken.add(passages[j].doc_id)
        used.update(group)

        def preference(j: int) -> tuple[int, int, int]:
            doc = passages[j].doc_id
            return (0 if doc in routed else 1, 0 if doc in preferred else 1, rank[j])

        out.append(min(group, key=preference))
    tail = (i for i in islice(iter(ranked), depth, None) if i not in used)
    if lazy:
        return LazyList(chain(out, tail))
    return out + list(tail)


def rrf(rankings: list[Sequence[int]], n: int, k: int, depth: int) -> np.ndarray:
    """Reciprocal rank fusion: each ranking adds 1 / (k + rank) for its top `depth` entries (rank from 1)."""
    fused = np.zeros(n)
    for r in rankings:
        top = np.asarray(list(r[:depth]), dtype=np.int64)
        fused[top] += 1.0 / (k + np.arange(1, len(top) + 1))
    return fused


def environment() -> dict[str, str]:
    return {"fastembed": version("fastembed"), "onnxruntime": version("onnxruntime"), "numpy": version("numpy")}


def _restrict(scores: np.ndarray, s: StructuredRetrieval, routed: set[str]) -> LazyList:
    """A ranking of only the routed documents' passages (best first, same tie-break)."""
    rows = np.concatenate([s.doc_rows[d] for d in sorted(routed) if d in s.doc_rows])
    sub = ranking(scores[rows], s.tie[rows])
    return LazyList((int(rows[i]) for i in sub), len(rows))


# -- systems --------------------------------------------------------------------------------------

def _index(structured: StructuredRetrieval, domain: str, embedder: str, windows_cfg: dict | None,
           aggregate: str) -> EmbeddingIndex:
    from rdagent.metadata import load_metadata

    cfg = WindowConfig(**windows_cfg) if windows_cfg else DEFAULT_WINDOWS
    meta = load_metadata(domain) if cfg.context != "heading" else None
    titles = {d: m.title for d, m in meta.items()} if meta else None
    return EmbeddingIndex(structured.passages, domain, EMBEDDERS[embedder], cfg, titles, meta, aggregate)


class VectorRetrieval:
    name = "vector"

    def __init__(self, structured: StructuredRetrieval, domain: str, embedder: str = DEFAULT_EMBEDDER,
                 windows: dict | None = None, aggregate: str = "max") -> None:
        self.s = structured
        self.index = _index(structured, domain, embedder, windows, aggregate)

    def config(self) -> dict[str, Any]:
        return {"embedding_model": self.index.spec.model, "window": self.index.cfg.window,
                "stride": self.index.cfg.stride, "k": self.s.k, "cite": self.s.cite,
                "min_overlap": self.s.min_overlap, "model": "none", "windows": len(self.index.windows),
                "embedding": self.index.info(), "libraries": environment()}

    def retrieval(self, question: str, tracer: Tracer) -> Retrieval:
        with tracer.span("retrieve", strategy="vector", embedding_model=self.index.spec.model) as span:
            scores = self.index.passage_scores(question)
            ranked = ranking(scores, self.s.tie)[:RETRIEVED_DEPTH]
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

    def __init__(self, structured: StructuredRetrieval, domain: str, preferred: Sequence[str] = (), *,
                 embedder: str = DEFAULT_EMBEDDER, windows: dict | None = None, aggregate: str = "max",
                 dedupe: str = "cross-doc", prefilter: str = "none") -> None:
        if prefilter not in ("none", "vector", "both", "boost"):
            raise ValueError(f"unknown prefilter {prefilter!r}")
        self.s = structured
        if prefilter == "both":
            structured.prefilter = True  # the keyword ranking then holds only the named documents
        self.index = _index(structured, domain, embedder, windows, aggregate)
        self.dedupe_mode, self.prefilter = dedupe, prefilter
        meta = None
        if dedupe == "applicability":
            from rdagent.metadata import load_metadata

            meta = load_metadata(domain)
        self.dups = None if dedupe == "off" else NearDuplicates(
            structured.passages, pair=pair_rule(dedupe, structured.passages, meta))
        self.preferred = list(preferred)

    def config(self) -> dict[str, Any]:
        return {"structured": self.s.config(), "embedding_model": self.index.spec.model,
                "window": self.index.cfg.window, "stride": self.index.cfg.stride, "rrf_k": self.rrf_k,
                "depth": self.depth, "prefilter": self.prefilter,
                "duplicates": {"mode": self.dedupe_mode, "measure": "jaccard of word 5-grams",
                               "threshold": DUPLICATE_JACCARD, "common_phrase_cutoff": COMMON_PHRASE,
                               "depth": self.dedupe_depth, "preferred_documents": self.preferred,
                               "pairs": self.dups.pairs() if self.dups else 0},
                "embedding": self.index.info(), "model": "none", "libraries": environment()}

    def fused(self, question: str) -> tuple[list[str], set[str], Sequence[int], np.ndarray]:
        cited, routed, kw_ranked, _ = self.s.keyword_ranking(question)
        vec_scores = self.index.passage_scores(question)
        if routed and self.prefilter in ("vector", "both"):
            vec_ranked: Sequence[int] = _restrict(vec_scores, self.s, routed)
        elif routed and self.prefilter == "boost":
            # Soft version: the named documents' passages first, then everything else, so a document
            # the question names but routing missed still reaches the fusion.
            rest = (i for i in ranking(vec_scores, self.s.tie) if self.s.passages[i].doc_id not in routed)
            vec_ranked = LazyList(chain(_restrict(vec_scores, self.s, routed), rest), len(self.s.passages))
        else:
            vec_ranked = ranking(vec_scores, self.s.tie)
        fused = rrf([kw_ranked, vec_ranked], len(self.s.passages), self.rrf_k, self.depth)
        ranked: Sequence[int] = ranking(fused, self.s.tie)
        if self.dups is not None:
            ranked = dedupe(ranked, self.dups, self.s.passages, routed, self.preferred, self.dedupe_depth,
                            one_per_doc=self.dedupe_mode != "same-doc", lazy=True)
        return cited, routed, ranked, fused

    def retrieval(self, question: str, tracer: Tracer) -> Retrieval:
        with tracer.span("retrieve", strategy="hybrid", embedding_model=self.index.spec.model) as span:
            cited, routed, ranked, scores = self.fused(question)
            out = self.s.select(ranked, scores, cited, routed, RETRIEVED_DEPTH)
            span.set(cited_sections=cited, routed_documents=sorted(routed), results=_results(out))
        return Retrieval(out, cited, routed, self.s.query_terms(question))

    def answer(self, question: str, tracer: Tracer) -> Answer:
        return self.s.extractive_answer(question, self.retrieval(question, tracer).results, tracer)


class HybridRerank(HybridRetrieval):
    name = "hybrid-rerank"
    candidates = 20

    def __init__(self, structured: StructuredRetrieval, domain: str, preferred: Sequence[str] = (),
                 **options: Any) -> None:
        require_rerank_opt_in()  # before any index build or model download
        super().__init__(structured, domain, preferred, **options)
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.reranker = TextCrossEncoder(RERANK_MODEL, cache_dir=model_cache())

    def config(self) -> dict[str, Any]:
        return {**super().config(), "rerank_model": RERANK_MODEL, "candidates": self.candidates}

    def retrieval(self, question: str, tracer: Tracer) -> Retrieval:
        with tracer.span("retrieve", strategy="hybrid-rerank", embedding_model=self.index.spec.model,
                         rerank_model=RERANK_MODEL) as span:
            cited, routed, ranked, _ = self.fused(question)
            pool = list(ranked[: self.candidates])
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
            rest = islice(iter(ranked), self.candidates, None)
            out = self.s.select(LazyList(chain(reranked, rest)), scores, cited, routed, RETRIEVED_DEPTH)
            span.set(cited_sections=cited, routed_documents=sorted(routed), pairs_scored=len(texts),
                     results=_results(out))
        return Retrieval(out, cited, routed, self.s.query_terms(question))
