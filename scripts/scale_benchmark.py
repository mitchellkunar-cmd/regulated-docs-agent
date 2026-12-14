"""Computational scaling benchmark: per-question retrieval time and memory at 10k to 1M sections.

    python scripts/scale_benchmark.py 10000 100000 [--legacy] [--json out.json]

This measures COMPUTATION ONLY. The corpus is the real FDA passages replicated under new ids (so text
statistics are realistic but every passage has exact copies), and window vectors are random unit
vectors of the real dimension (the arithmetic doesn't depend on the values). Neither says anything
about retrieval QUALITY at that size; accuracy is measured only on the real corpus and eval set.

Run one size per process when you want peak memory (`peak_memory_mb` is the process's high-water
mark, so a second size in the same process reports the larger of the two).

For each size it reports: keyword index build and cached load time, keyword ranking per question,
vector scoring per question, hybrid fusion per question (near-duplicate collapse off: replicated text
makes it degenerate), and the memory held by the index and the vectors. With --legacy it also times
the original algorithms (score every passage in Python, sort the whole corpus in Python, np.maximum.at)
on the same data, for a before/after comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from rdagent.domain import load_domain
from rdagent.ingest import load_passages
from rdagent.retrieval.embeddings import windows
from rdagent.retrieval.ranking import ranking
from rdagent.systems import _titles
from rdagent.systems.semantic import rrf
from rdagent.systems.structured import StructuredRetrieval

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from embedding_benchmark import peak_memory_mb

QUESTIONS = [
    "What does 211.192 require when a batch fails to meet its specifications?",
    "Which firms were cited for inadequate cleaning validation of shared equipment?",
    "How long must batch production records be retained after the expiration date?",
    "What did FDA find at Conopco about its quality unit?",
]


def synthetic(base: dict, n: int) -> dict:
    out, items, k = {}, list(base.values()), 0
    while len(out) < n:
        for p in items:
            if len(out) >= n:
                break
            pid = f"{p.passage_id}~{k}"
            out[pid] = replace(p, passage_id=pid, doc_id=f"{p.doc_id}~{k}")
        k += 1
    return out


def median_time(fn, reps: int) -> float:
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return sorted(times)[len(times) // 2]


def legacy_keyword(s: StructuredRetrieval, question: str) -> list[int]:
    """The original: BM25 for every passage in Python, then a Python sort of the whole corpus."""
    from collections import Counter

    if not hasattr(s, "_legacy_docs"):
        docs = [Counter() for _ in s.passages]
        for t, (ix, tf) in s.postings.items():
            for i, f in zip(ix.tolist(), tf.tolist(), strict=True):
                docs[i][t] = f
        s._legacy_docs = docs
    _, routed, _ = s.route(question)
    q = s.query_terms(question)
    lengths = s.lengths.tolist()

    def bm25(i: int) -> float:
        d, length, out = s._legacy_docs[i], lengths[i], 0.0
        for t in q:
            f = d.get(t, 0)
            if f:
                out += s.idf[t] * f * (s.k1 + 1) / (f + s.k1 * (1 - s.b + s.b * length / s.avg_len))
        return out

    scores = [bm25(i) for i in range(len(s.passages))]
    top = max(scores) or 1.0
    return sorted(range(len(s.passages)), key=lambda i: (-(scores[i] + (s.route_bonus * top if s.passages[i].doc_id in routed else 0.0)), s.passages[i].passage_id))


def run(n: int, legacy: bool, dim: int = 384) -> dict:
    base = load_passages("fda_manufacturing")
    domain = load_domain(ROOT / "domains" / "fda_manufacturing.yaml")
    titles = _titles("fda_manufacturing")
    per_passage = sum(len(windows(p)) for p in base.values()) / len(base)
    passages = synthetic(base, n)
    res: dict = {"sections": n, "windows": round(n * per_passage), "dim": dim}
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["RDA_INDEX_CACHE"] = tmp
        t = time.perf_counter()
        s = StructuredRetrieval(passages, domain, titles)
        res["keyword_build_s"] = time.perf_counter() - t
        del s
        t = time.perf_counter()
        s = StructuredRetrieval(passages, domain, titles)
        res["keyword_cached_load_s"] = time.perf_counter() - t
        res["keyword_index_mb"] = sum(ix.nbytes + tf.nbytes for ix, tf in s.postings.values()) / 1e6
        res["keyword_index_file_mb"] = sum(f.stat().st_size for f in Path(tmp).glob("*.npz")) / 1e6
    reps = 3 if n >= 100_000 else 7

    def keyword():
        for q in QUESTIONS:
            _, _, ranked, _ = s.keyword_ranking(q)
            ranked[:100]
            s.select(ranked, s.bm25_scores(s.query_terms(q)), [], set(), 10)

    res["keyword_ms"] = median_time(keyword, reps) / len(QUESTIONS) * 1e3

    rng = np.random.default_rng(0)
    nw = res["windows"]
    vecs = rng.standard_normal((nw, dim), dtype=np.float32)
    for a in range(0, nw, 100_000):  # in chunks: a whole-array norm would need a second copy
        vecs[a:a + 100_000] /= np.linalg.norm(vecs[a:a + 100_000], axis=1, keepdims=True)
    owner = np.sort(np.concatenate([np.arange(n), rng.integers(0, n, nw - n)]))
    starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    q = vecs[1]
    res["vectors_mb"] = vecs.nbytes / 1e6

    def vector():
        sims = vecs @ q
        best = np.maximum(np.maximum.reduceat(sims, starts), np.float32(-1.0))
        return ranking(best, s.tie)[:100]

    res["vector_ms"] = median_time(vector, reps) * 1e3
    res["matmul_only_ms"] = median_time(lambda: vecs @ q, reps) * 1e3

    def hybrid():
        _, _, kw, _ = s.keyword_ranking(QUESTIONS[0])
        vec = vector()
        fused = rrf([kw, vec], n, 60, 100)
        ranked = ranking(fused, s.tie)
        return s.select(ranked, fused, [], set(), 10)

    res["hybrid_ms"] = median_time(hybrid, reps) * 1e3

    if legacy:
        ids = [p.passage_id for p in s.passages]

        def legacy_vector():
            sims = vecs @ q
            best = np.full(n, -1.0, dtype=np.float32)
            np.maximum.at(best, owner, sims)
            return sorted(range(n), key=lambda i: (-float(best[i]), ids[i]))[:100]

        lreps = 1 if n >= 100_000 else 3
        res["legacy_keyword_ms"] = median_time(lambda: [legacy_keyword(s, x) for x in QUESTIONS], lreps) / len(QUESTIONS) * 1e3
        res["legacy_vector_ms"] = median_time(legacy_vector, lreps) * 1e3
    res["peak_memory_mb"] = peak_memory_mb()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", nargs="*", type=int, default=[10_000, 100_000])
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--json", type=Path, help="merged into an existing file by section count")
    args = ap.parse_args()
    rows = []
    for n in args.sizes:
        r = run(n, args.legacy)
        rows.append(r)
        print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}))
    if args.json:
        old = json.loads(args.json.read_text(encoding="utf-8")) if args.json.exists() else []
        merged = {r["sections"]: r for r in old} | {r["sections"]: r for r in rows}
        args.json.write_text(json.dumps([merged[k] for k in sorted(merged)], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
