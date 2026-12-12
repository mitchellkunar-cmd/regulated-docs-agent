# Changelog

Each version has a full record in `docs/releases/`, with its scores and the hashes needed to reproduce them.

## v0.3.0 (2026-12-11)

Domain synonyms and a run comparison tool. Synonyms raised structured search 9 to 18 points on dev and left test recall unchanged. See [docs/releases/v0.3.0.md](docs/releases/v0.3.0.md).

- **Query synonyms** (`query_synonyms` in each domain file): plain words mapped to document vocabulary and added to the keyword query.
- **Finding:** dev recall for structured search went from 82.8% to 91.4% (FDA) and 68.5% to 86.1% (insurance). Test recall didn't change for any system; the only test gain is two insurance answers (26.1% to 34.8%). The list was written from dev misses, so it fit them. This is the second dev result the held-out split has caught.
- **`compare` command:** two runs side by side, with recall, answer accuracy, abstention, latency, tokens and cost, and the cases that changed.
- **Token totals** in every run summary.
- **Known issue:** one dev case (`fda-006`) now retrieves the right section but abstains, so structured FDA abstention fell from 79.7% to 78.3% on the full set. Left as found rather than tuned after test, and recorded with the promoted baseline.

## v0.2.1 (2026-12-11)

A stronger reranker, tried on dev and rejected. No system changed and no test scores were computed. See [docs/releases/v0.2.1.md](docs/releases/v0.2.1.md).

- **Tried:** jina-reranker-v1-turbo-en in place of ms-marco-MiniLM-L-6-v2, on windows and on whole passages.
- **Result:** worse on dev in both domains (FDA 91.4% to 87.9%, insurance 76.9% to 72.2%; 1 case better, 4 worse). It failed the both-halves rule, so the held-out split was left unspent.
- **Added:** `scripts/compare_rerankers.py`, which compares any fastembed reranker inside `hybrid-rerank` on dev only.

## v0.2.0 (2026-12-11)

Five retrieval systems compared on held-out questions. None reaches the 93% recall@5 target: the best are 81.7% on FDA (structured search) and 89.5% on insurance (hybrid). See [docs/releases/v0.2.0.md](docs/releases/v0.2.0.md).

- **Frozen dev/test split** (`evals/splits.json`, audit ledger entry 9), committed before any tuning. Systems are tuned on dev; test is run once per release. New questions get their own split by hash, and existing ones never move.
- **Structured search** (`structured`): section lookup, document routing by name, fielded BM25 with stemming, per-document diversity.
- **Vector, hybrid and hybrid-rerank systems**, all local and free: bge-small embeddings, reciprocal rank fusion, near-duplicate collapsing by shared text, and an ms-marco-MiniLM-L-6-v2 cross-encoder.
- **Finding:** the reranker led on dev (FDA 91.4%) and fell back on test (75.0%). The held-out split caught a 16-point overstatement.
- **Review before the test run.** An independent code review found and fixed:
  - duplicate collapsing that merged different firms' violations;
  - a merge that could swallow two passages of one document;
  - a CI draft that would have computed held-out scores on every push;
  - split instability when questions are added;
  - an incomplete reproducibility record.
- **Gate:** the semantic systems are gated in CI on the dev split, with a one-question tolerance for model differences between platforms.
- **Regression:** structured search's insurance answer accuracy is below the baseline's (36.4% to 29.5% on the full set; 6 cases worse, 3 better). In 4 of the worse cases the right section is retrieved, but not in the top 2 the extractive answer quotes. In the other 2, it answered a question it should have declined. Found after test results were seen, so not tuned away. The model-backed answerer replaces the extractive one.

## v0.1.0 (2026-12-11)

The corpus, the 113-question eval set, the eval harness and a BM25 keyword baseline. See [docs/releases/v0.1.0.md](docs/releases/v0.1.0.md).
