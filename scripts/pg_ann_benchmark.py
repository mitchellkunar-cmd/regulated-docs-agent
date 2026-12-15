"""Approximate (HNSW) vs exact vector search in pgvector: recall, latency, build time and size.

    python scripts/pg_ann_benchmark.py real                 # real vectors of real text
    python scripts/pg_ann_benchmark.py synthetic 100000     # computational: random vectors

`real`: every distinct vector in the bge-small embedding cache (windows of the real corpus at every
window size and context tried in the chunking experiments: real text, real embeddings), loaded as
one-window sections of a benchmark tenant; queries are the real eval and adversarial questions.
Recall here is representative of this corpus's geometry, at a modest size.

`synthetic N`: N sections of 3 windows of random unit vectors; queries are data vectors plus Gaussian
noise of 0.05 per dimension, which at 384 dimensions is about as long as the vector itself, so queries
are effectively random points. Random vectors have no neighborhood structure: the "exact top 10" of a
random query is a set of near-ties, and recall against it says little about recall on real
embeddings (use `real` for that). This mode is for latency, build time and size at scale.

Both go through the real query path (reader role, row-level security, joins, section aggregation)
and report recall@10 of sections against exact search for several ef_search and candidate counts,
end-to-end latency, and the server-side time of the index scan alone (EXPLAIN ANALYZE). The benchmark
tenant and its index are removed at the end (--keep to leave them).
"""

from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from pathlib import Path

import numpy as np

from rdagent.retrieval.embeddings import EMBEDDERS, Embedder, EmbeddingStore
from rdagent.store import pg
from rdagent.store.base import Principal

ROOT = Path(__file__).resolve().parents[1]
# (hnsw.ef_search, candidate windows taken from the index before aggregating to sections)
SETTINGS = [(40, 40), (40, 100), (100, 100), (200, 200), (400, 400)]
K = 10


def load(tenant: str, key: str, config: str, vectors: np.ndarray, owner: np.ndarray, per_doc: int = 50) -> float:
    """Bulk-load as the bootstrap user (COPY; the benchmark measures search, not ingestion)."""
    n_sections = int(owner.max()) + 1
    t = time.perf_counter()
    with pg.connect("admin") as conn:
        conn.execute("SET synchronous_commit = off")
        docs = (n_sections + per_doc - 1) // per_doc
        with conn.cursor().copy("COPY rda.documents (tenant_id, doc_id, domain, title, doc_type) FROM STDIN") as cp:
            for d in range(docs):
                cp.write_row((tenant, f"d{d}", "bench", f"Doc {d}", "bench"))
        with conn.cursor().copy("COPY rda.document_access (tenant_id, doc_id, group_id) FROM STDIN") as cp:
            for d in range(docs):
                cp.write_row((tenant, f"d{d}", "bench"))
        version = {}
        with conn.cursor().copy("COPY rda.document_versions (tenant_id, doc_id, content_sha256) FROM STDIN") as cp:
            for d in range(docs):
                cp.write_row((tenant, f"d{d}", f"bench-{d}"))
        for vid, doc in conn.execute("SELECT version_id, doc_id FROM rda.document_versions WHERE tenant_id = %s", (tenant,)):
            version[doc] = vid
        with conn.cursor().copy("COPY rda.sections (version_id, tenant_id, doc_id, passage_id, section, ordinal, body, sha256) FROM STDIN") as cp:
            for s in range(n_sections):
                doc = f"d{s // per_doc}"
                cp.write_row((version[doc], tenant, doc, f"{doc}#s{s:08d}", f"s{s}", s % per_doc, "", ""))
        pk = {pid: spk for spk, pid in conn.execute("SELECT section_pk, passage_id FROM rda.sections WHERE tenant_id = %s", (tenant,))}
        with conn.cursor().copy("COPY rda.embedding_windows (section_pk, tenant_id, doc_id, model_key, config, ordinal, text_sha256, embedding) "
                                "FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["bigint", "text", "text", "text", "text", "integer", "text", "vector"])
            for w, s in enumerate(owner.tolist()):
                doc = f"d{s // per_doc}"
                cp.write_row((pk[f"{doc}#s{s:08d}"], tenant, doc, key, config, w, "", vectors[w]))
        conn.commit()
        conn.execute("ANALYZE rda.embedding_windows")
        conn.commit()
    return time.perf_counter() - t


def execution_ms(plan: str) -> float:
    return float(re.search(r"Execution Time: ([\d.]+) ms", plan).group(1))


def run(mode: str, n: int, keep: bool, m: int = 32, ef_construction: int = 200) -> dict:
    tenant = f"bench-{uuid.uuid4().hex[:6]}"
    rng = np.random.default_rng(0)
    if mode == "real":
        spec = EMBEDDERS["bge-small"]
        store = EmbeddingStore(spec)
        vectors = store.vectors.astype(np.float32)
        owner = np.arange(len(vectors))
        from ranking_snapshot import questions  # scripts/ is on the path when run as a script

        emb = Embedder(spec)
        queries = [emb.query(q) for d in ("fda_manufacturing", "insurance") for _, q in questions(d)]
        dim = spec.dim
    else:
        dim, per = 384, 3
        vectors = rng.standard_normal((n * per, dim), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        owner = np.repeat(np.arange(n), per)
        picks = rng.choice(len(vectors), 100, replace=False)
        queries = [(vectors[i] + 0.05 * rng.standard_normal(dim).astype(np.float32)) for i in picks]
        queries = [q / np.linalg.norm(q) for q in queries]
    key, config = f"bench-{mode}@{dim}", "bench"
    out: dict = {"mode": mode, "sections": int(owner.max()) + 1, "windows": len(vectors), "dim": dim,
                 "queries": len(queries), "k": K, "m": m, "ef_construction": ef_construction}
    with pg.connect("admin", autocommit=True) as admin:
        pg.ensure_tenant(admin, tenant, tenant, ["bench"])
        pg.register_model(admin, key, "benchmark", dim, {"benchmark": mode})
    try:
        out["load_s"] = load(tenant, key, config, vectors, owner)
        principal = Principal(tenant, frozenset({"bench"}))
        with pg.connect("reader") as conn:
            store_pg = pg.PgVectorStore(conn)
            exact, t_exact = [], []
            for q in queries:
                t = time.perf_counter()
                exact.append([h.passage_id for h in store_pg.search(principal, key, config, q, K)])
                t_exact.append(time.perf_counter() - t)
            out["exact_ms_p50"] = 1000 * float(np.median(t_exact))
            out["exact_ms_p95"] = 1000 * float(np.percentile(t_exact, 95))
        with pg.connect("admin", autocommit=True) as admin:
            admin.execute("SET maintenance_work_mem = '1GB'")
            t = time.perf_counter()
            name = pg.create_ann_index(admin, key, config, dim, m, ef_construction)
            out["index_build_s"] = time.perf_counter() - t
            out["index_mb"] = admin.execute("SELECT pg_relation_size(%s)", (f"rda.{name}",)).fetchone()[0] / 1e6
            out["table_mb"] = admin.execute("SELECT pg_total_relation_size('rda.embedding_windows')").fetchone()[0] / 1e6
        out["ann"] = []
        with pg.connect("reader") as conn:
            store_pg = pg.PgVectorStore(conn)
            for ef, cand in SETTINGS:
                recalls, times = [], []
                for q, truth in zip(queries, exact, strict=True):
                    t = time.perf_counter()
                    got = [h.passage_id for h in store_pg.search(principal, key, config, q, K, exact=False,
                                                                 ef_search=ef, candidates=cand)]
                    times.append(time.perf_counter() - t)
                    recalls.append(len(set(got) & set(truth)) / max(1, len(truth)))
                # Server-side time of the index scan alone (the rest is round trips and the join).
                scan = [execution_ms(store_pg.search(principal, key, config, q, K, exact=False, ef_search=ef,
                                                     candidates=cand, explain="analyze")) for q in queries[:30]]
                row = {"ef_search": ef, "candidates": cand, "recall_at_10": float(np.mean(recalls)),
                       "min_recall": float(np.min(recalls)), "zero_recall_queries": int(sum(r == 0 for r in recalls)),
                       "ms_p50": 1000 * float(np.median(times)), "ms_p95": 1000 * float(np.percentile(times, 95)),
                       "index_scan_ms_p50": float(np.median(scan))}
                out["ann"].append(row)
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
            # Confirm the planner used the HNSW index for the very query that was timed.
            plan = store_pg.search(principal, key, config, queries[0], K, exact=False, ef_search=40,
                                   candidates=100, explain=True)
            out["uses_hnsw_index"] = "Index Scan using ann_" in plan
            out["plan"] = re.sub(r"'\[[^\]]*\]'", "'[query vector]'", plan)
    finally:
        if not keep:
            with pg.connect("admin", autocommit=True) as admin:
                admin.execute("DELETE FROM rda.tenants WHERE tenant_id = %s", (tenant,))
                admin.execute("DELETE FROM rda.embedding_models WHERE model_key = %s", (key,))
                for (idx,) in admin.execute("SELECT indexname FROM pg_indexes WHERE schemaname = 'rda' AND indexdef LIKE %s",
                                            (f"%{key}%",)).fetchall():
                    admin.execute(f'DROP INDEX IF EXISTS rda."{idx}"')
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["real", "synthetic"])
    ap.add_argument("n", nargs="?", type=int, default=10_000, help="sections (synthetic mode)")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--m", type=int, default=32)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    res = run(args.mode, args.n, args.keep, args.m, args.ef_construction)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "ann"}))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(args.json.read_text(encoding="utf-8")) if args.json.exists() else []
        old = old if isinstance(old, list) else [old]
        same = (res["mode"], res["sections"], res["m"], res["ef_construction"])
        rows = [r for r in old if (r.get("mode"), r.get("sections"), r.get("m"), r.get("ef_construction")) != same]
        args.json.write_text(json.dumps([*rows, res], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
