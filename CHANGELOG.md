# Changelog

Each version has a full record in `docs/releases/`, with its scores and the hashes needed to reproduce them.

## Unreleased

- **Frozen dev/test split** (`evals/splits.json`, audit ledger entry 9), committed before any search tuning. Systems are tuned on dev, and test is only reported.
- **Structured search** (`structured`): section lookup, document routing by name, fielded BM25 with stemming, and per-document diversity. Recall@5 on test: FDA 68.3% to 81.7%, insurance 74.6% to 88.6%. The 93% target isn't met yet.
- **Regression:** insurance answer accuracy fell from 36.4% to 29.5% on the full set (6 cases worse, 3 better). In 4 of the worse cases the right section is in the top 5 but not in the top 2 that the extractive answer quotes. In the other 2, the system answered an unanswerable question that the baseline had declined. This was found after the test results were seen, so it wasn't tuned away; the model-backed answerer replaces the extractive one.

## v0.1.0 (2026-12-11)

The corpus, the 113-question eval set, the eval harness and a BM25 keyword baseline. See [docs/releases/v0.1.0.md](docs/releases/v0.1.0.md).
