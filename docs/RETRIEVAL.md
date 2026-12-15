# Retrieval architecture

How a question becomes ranked, citable sections; what each stage was measured to do; and the
recommended configuration. Storage backends (in-memory and PostgreSQL + pgvector) are in
[STORAGE.md](STORAGE.md); every experiment cited here is in [EXPERIMENTS.md](EXPERIMENTS.md).

All accuracy numbers below are on the **dev** split (FDA 34 questions, 29 answerable; insurance 21,
18 answerable), with the deterministic evidence answerer. One question moves an answer count by one
and recall by 3 to 6 points. Nothing in this document was tuned on test.

## Pipeline

```
question
  ├─ structured: cited-section lookup ─ document routing (names, aliases) ─ fielded BM25 + synonyms
  ├─ vector:     embed query ─ score every window ─ section = best window          (optional)
  └─ hybrid:     reciprocal rank fusion of the two ─ near-duplicate collapse        (optional)
        ─ selection: cited sections first, at most 3 per document, routed documents kept
        ─ optional cross-encoder rerank of the top 20
        ─ answerer (evidence: quotes; grounded: model with claim verification)
```

| Retriever | What it is good at | Weakness |
|---|---|---|
| Structured | exact section references ("211.192"), named firms and policies, headings; sub-millisecond | vocabulary mismatch ("keep" vs "retained") |
| Vector | paraphrase | can't tell near-identical documents apart without help (E9); weakest alone on FDA |
| Hybrid | both, fused | inherits vector's noise on documents that share text |
| Hybrid + rerank | dev only: test showed no gain at 1,000x the latency (v0.2.0, v0.2.1) | |

Structured retrieval is not replaced by database text search anywhere: section resolution, routing
and fielded scoring run in the application on either storage backend.

## Engine (E6)

Same rankings, bit for bit, on all 131 eval and adversarial questions; faster at scale:

- **Keyword scoring from an inverted index.** Postings are NumPy arrays per term (section index, field-
  weighted term frequency); a query touches only sections containing its terms. BM25 is computed in the
  same floating-point order as before, so scores are identical.
- **Top-k selection.** `np.partition` for the head plus exact tie handling, with a full sort only if a
  caller reads past the head (`rdagent/retrieval/ranking.py`). Ties break on passage id, as before.
- **Window-to-section aggregation** with `np.maximum.reduceat` over contiguous window runs.
- **Document-name routing** by n-gram dictionary lookup instead of scanning every alias.
- **Persistent indexes.** The keyword index is saved as `.npz` (no pickle), keyed by a hash of the
  index format, field weights, tokenizer signature and every section's id, text hash, title and
  section. Any change rebuilds it.
- **Incremental embeddings.** Vectors are stored per model identity (model, ONNX source and file,
  library version, document prefix, normalization) and keyed by the SHA-256 of exactly the text
  embedded, so a changed section, window size or context re-embeds only the texts that changed.

## Selection rules (E7)

The audit suspected that cross-document near-duplicate collapse and the three-per-document cap caused
the multi-document failures. Tested one at a time: they don't, on dev. Retrieval already finds every
gold document in the top 5 for 6 of the 7 multi-document dev questions; the losses are in the answer
step. Kept as defaults, with switches (`dedupe`, `max_per_doc`, `allocate`, `neighbors`,
`prefilter`, `vector_prefilter`) for further work:

| Switch | Options | Finding |
|---|---|---|
| `dedupe` (hybrid) | `cross-doc` (default), `same-doc`, `applicability`, `off` | no answer changes; off loses ins-025, because the scenario's form preference lives in dedupe |
| `max_per_doc` | 3 (default), any int, `dynamic`, `None` | off or dynamic raises R@10, loses ins-025 in hybrid |
| `allocate` | 1 (default), n | round-robin of each named document's top n: no change |
| `neighbors` | 0 (default), n | adjacent sections at half score: hurts R@3 |
| `prefilter` / `vector_prefilter` | hard filter to named documents; `boost` | hard filters drop a document when routing misses one (fda-038); `boost` ranks named documents first and keeps the rest |

## Contextual embeddings (E9)

| `windows` option | Values | Finding |
|---|---|---|
| `window`, `stride` | 160, 120 (default) | 80 to 320 words, 50% to 75% overlap: no setting better on both domains |
| `aggregate` | `max` (default), `top2` | no consistent gain |
| `context` | `heading` (default), `title`, `title+meta`, `heading+defs`, `title+defs` | **`title` helps both domains in vector and hybrid**; metadata words hurt; definitions help insurance, hurt FDA |

Hybrid with the title context: FDA 27 to 29 of 34, insurance 15 to 17 of 21, no new wrong answers to
questions that should be declined.

## Scale (measured, computation only)

`scripts/scale_benchmark.py`, `results/bench/scale_engine.json`: the real FDA sections replicated under
new ids and random unit vectors, in memory, on this laptop (i5-1335U, 16 GB). These measure
computation; they say nothing about retrieval quality at that size.

| Sections (windows) | Keyword ranking | Vector scoring | Hybrid | Keyword index (build / cached load) | Index + vectors in memory |
|---|---|---|---|---|---|
| 10k (31k) | 0.6 ms | 2.5 ms | 3.9 ms | 6 s / 1.5 s | 20 MB + 47 MB |
| 100k (308k) | 8.9 ms | 25.7 ms | 46 ms | 70 s / 14 s | 204 MB + 473 MB |
| 1M (3.08M) | 112 ms | 180 ms | 265 ms | 641 s / 114 s | 2.0 GB + 4.7 GB (peak resident 5.8 GB; Windows paged the rest) |

Per question, before the engine rewrite: keyword ranking 23 ms at 10k and 1,765 ms at 100k. At 1M,
in-memory hybrid search is still a quarter-second per question; the cost is memory and the cold load.
Beyond that, or with many tenants, use the database backend ([STORAGE.md](STORAGE.md)), where HNSW
search was 22 to 60 ms per question at 300k windows (E13).

## Embedding models (E11)

| Model | Dev hybrid, heading context (FDA, insurance) | Dev hybrid, title context | Embed speed | Query p50 | Peak memory | Disk |
|---|---|---|---|---|---|---|
| bge-small-en-v1.5 (default) | 27, 15 | 29, 17 | 4.0 windows/s | 11 ms | 461 MB | 67 MB |
| bge-base-en-v1.5 | 28, 14 | 30, 18 | 1.2 windows/s | 29 ms | 934 MB | 219 MB |

The query instruction BGE recommends made no difference. bge-large and multilingual-e5-large were
not downloaded: the step from small to base bought at most one dev question per domain. BGE-M3 needs
PyTorch and offers features (multilingual, long context, sparse vectors) this corpus doesn't use.
Context mattered more than model size.

## Held-out check (E12)

Run once on the test split after every setting was fixed on dev (test was seen in earlier releases,
so this is an observed benchmark):

| Test | FDA answers (35) | FDA recall@5 | Insurance answers (23) | Insurance recall@5 | Answered a question to decline |
|---|---|---|---|---|---|
| structured+evidence | 24 | 81.7% | 12 | 88.6% | 4 of 5, 4 of 4 |
| hybrid+evidence | 21 | 73.3% | 16 | 89.5% | 4 of 5, 4 of 4 |
| **hybrid(ctx-title)+evidence** | **24** | 76.7% | **17** | **94.7%** | 4 of 5, 4 of 4 |

## Recommended configuration

| Use | Configuration | Why |
|---|---|---|
| Default | `hybrid+evidence` with `{"retriever": {"windows": {"context": "title"}}}`, bge-small, exact in-memory search | best answers over both domains on dev (46 of 55) and test (41 of 58); never fewer answers than structured in either domain |
| Default when a model is allowed | the same retriever with the grounded answerer (`hybrid(ctx-title)+grounded`) | test 48 of 58 on Claude Haiku 5.5, 2 of 9 questions to decline answered (E15) |
| No embedding model, lowest latency, exact citations | `structured+evidence` | best FDA recall@5 (81.7% test) and citation precision; 0.5 to 0.7 ms per question |
| Evaluation and CI | exact search, in memory | deterministic, no services; pgvector exact search returns the same rankings |
| Multi-tenant service | PostgreSQL + pgvector backend, exact search up to the size where its latency is acceptable, then HNSW (m=32, ef_construction=200, ef_search 40 to 100, 100 candidates) | row-level security per tenant and group; approximate recall@10 0.99 on the real vectors |

The code defaults (heading context) are unchanged so earlier runs reproduce; the default above is
named by its options:

```bash
python -m rdagent.evals run --system "hybrid(ctx-title)+evidence" \
    --options '{"retriever": {"windows": {"context": "title"}}}' --split dev
```

## Limitations

- **Abstention is not a retrieval problem.** Every retrieval configuration with the evidence answerer
  answers 4 of 5 FDA and 4 of 4 insurance test questions it should decline, and no retrieval signal
  tried separates them (E0, E10). The grounded answerer on Claude Haiku 5.5 brings that to 1 of 5 and
  1 of 4 (E15); nine questions are too few to state a rate.
- **FDA retrieval is now the main loss.** With the grounded answerer, 4 of 8 answerable FDA test misses
  have no gold section in the top 5 (E15).
- Small question sets: one question moves an answer count by 3 to 6 points. Dev differences of one
  question per domain (bge-base, boost prefilter, definitions on insurance) are not evidence.
- Test has been observed in several releases; a fresh, independently written held-out set is needed
  for a clean number.
- Hybrid and vector need the embedding model at query time (~11 ms per query on this CPU, and several
  times that right after a large embedding batch in the same model instance).
- Document routing is lexical. A question naming a document the routing doesn't resolve (fda-038)
  loses that document under a hard prefilter; the boost prefilter avoids that but was designed on dev.
- Definitions are scoped to their document and to CFR parts their section names; other cross-document
  definitions are not modeled.
- The insured's preferred policy form lives inside near-duplicate collapse; it belongs in tenant
  metadata (which forms a tenant holds).
- Scale results beyond the real corpus are computational only (synthetic text and random vectors);
  they say nothing about retrieval quality at that size.
