# Changelog

Each version has a full record in `docs/releases/`, with its scores and the hashes needed to reproduce them.

## v0.4.0 (release candidate 4, 2026-12-15)

First release of the v0.4 work (v0.1.0 to v0.3.0 are already public). Default configuration A and experimental candidate E frozen; demo app; validation infrastructure; publication audit; CI integrity checks. Full notes: [docs/releases/v0.4.0.md](docs/releases/v0.4.0.md).

- **Release candidate 4 (README):** the required independent-research statement, lost in the rc.2 README reorganization, is restored verbatim as the README's second paragraph; the improvement report's readiness verdict no longer says "close to ready for a supervised pilot".
- **Release candidate 3 (CI fixes):** a plain `pytest` run (the documented command) could not import the shared test fixtures; the repository root is added to pytest's import path. `constraints/frozen-candidates.txt` pins the embedding stack the candidates were frozen with (a fresh install resolved fastembed 0.10.0, which the full candidate check correctly flagged); CI installs with it and audits it. Gitleaks false positives (cache keys) recorded in `.gitleaksignore`. No code, test, gate or candidate change.
- **Release candidate 2 (publication fixes):** the reranker with an unverified model license is removed from supported paths and CI; statute re-sourcing tool and corpus-version rules; client references removed; CI runs on every branch, with a clean PyPI install, wheel check, Gitleaks and pip-audit; pytest ≥ 9.0.3 (CVE-2025-71176); README first screen, case study, results and security docs.
- **Phase 5 (publication):** phase 4 report corrected (paired gain +4 question-runs, 1.33 per run; McNemar caution; zero observed is not a zero rate); explicit completeness-check error fallback; candidates A and E frozen with hashes; demo app (`python -m rdagent.app`); validation intake, sealing and agreement tools; secret and personal-data scan of files and history; third-party notices; numpy made a core dependency; README rewritten.

Retrieval and answering separated; a deterministic evidence answerer; a model-backed grounded answerer, now measured on Claude Haiku 5.5; a faster retrieval engine; contextual embeddings; an optional PostgreSQL + pgvector backend with row-level security; deeper metrics; adversarial cases. Details: [docs/IMPROVEMENT_REPORT.md](docs/IMPROVEMENT_REPORT.md), [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) (E0 to E20), [docs/RETRIEVAL.md](docs/RETRIEVAL.md) and [docs/STORAGE.md](docs/STORAGE.md).

- **Verification pipeline, second pass, routing and retrieval intelligence (E21–E28, options, not default)** ([docs/VERIFICATION_PIPELINE.md](docs/VERIFICATION_PIPELINE.md)):
  - **What was added:**
    - an 8-step semantic verification backend with deterministic citation, quote, value and modality checks (modality used as signals);
    - an LLM verifier in individual, bounded-parallel or batched mode, with optional repair and an answer rebuilt from verified claims;
    - a separate post-generation sufficiency judge with one bounded follow-up search;
    - trigger-based escalation to a stronger model;
    - evidence-planning and multi-query retrievers;
    - a provider-agnostic judge interface, a blind human-review page, validation-set intake;
    - transactional spending reservations.
  - **Results on identical recorded answers (73 questions):**
    - verification alone: 58 correct, against 65 for the original answerer;
    - with repair, the second pass and the follow-up search: 67, 65 and 62 against 65, 65 and 60 (not significant).
  - **What stays and what was rejected:** the default is unchanged. Sonnet 5.5 escalation, cross-encoder reranking and evidence planning were rejected.
  - **Claim benchmark:** its split leaked across passages and was re-split by source passage; the conclusions hold. Phase spend $2.04.
- **Evidence sufficiency (E17, option, not default)** ([docs/SUFFICIENCY.md](docs/SUFFICIENCY.md)): six outcomes (supported, supported with limitations, clarification required, conflicting, insufficient evidence, unreliable extraction); a definitive answer only when every core requirement is established by a verified claim; the free-text answer rebuilt from sentences that pass the check. On 21 new development cases 12/21 → 19/21 (redacted values 0/6 → 6/6). On ordinary dev questions it declines too much (insurance 20/21 → 15/21, FDA 30/34 → 28/34), so it stays off by default.
- **Claim verifiers compared (E18)** ([docs/CLAIM_VERIFICATION.md](docs/CLAIM_VERIFICATION.md)): 408 constructed claims. Unsupported accepted / supported rejected (evaluation half): lexical 109/150, 5/59; local NLI 7/150, 28/59; LLM verifier 3/150, 7/59. The gate is still lexical; nothing is claimed as semantically grounded.
- **Scorer v2 draft (E20)** ([docs/SCORER_V2.md](docs/SCORER_V2.md)): semantic components beside the frozen v1; with a local NLI judge it fixes none of v1's 8 failures and adds 5 doubtful ones. A 43-row human labeling sheet is ready; adoption criteria are fixed in advance. v1 remains the reported scorer.
- **Reporting integrity (E16)**: frozen baseline with hashes (`results/frozen/2026-12-15/`, tag `baseline-2026-12-15`), metric reconciliation, leakage audit, test reclassified as a historical benchmark.
- **Grounded answerer on a real model (E15).** `hybrid(ctx-title)+grounded` on Claude Haiku 5.5, test run once: FDA 26/35 (74.3%), insurance 22/23 (95.7%). It answered 2 of 9 test questions it should decline (the deterministic answerers: 8 of 9) and wrongly declined none of 49 answerable ones. No claim in an answer failed the lexical support checker (a word-level check, not semantic verification). Citation precision 68 to 73% (evidence answerer: 24 to 26%). About $0.002 and 4 to 7 s (p50) per question; p95 18 to 21 s. Adversarial: 15 of 18 handled correctly (evidence answerer: 9). Total model spend for every run in this release: $0.68 (487 calls) of the $2 cap.
- **Spending cap** (`rdagent/answer/budget.py`): each call's worst case is reserved before it is sent, actual spend is recorded from the response's usage, and the cap persists across processes. A run stops when the next call could cross it.
- **API key from a file** (`ANTHROPIC_API_KEY_FILE`, text or .docx), read at call time and never logged.
- **Retrieval engine** (E6): inverted-index BM25 and top-k selection, rankings identical on all 131 questions; keyword ranking at 100k sections 1,765 ms to 8.9 ms. Measured to 1M sections in memory (E14): 265 ms per hybrid question.
- **Contextual embeddings** (E9): the document title prepended to each window helps both domains; held on test (E12). Definitions from "Definitions" sections, scoped per document, help insurance only.
- **Selection ablations** (E7): near-duplicate collapse and the per-document cap are not why multi-document questions fail on dev. A `boost` prefilter ranks named documents first without dropping the rest.
- **Embedding models** (E11): bge-base buys at most one dev question per domain at three times the cost; bge-small stays.
- **PostgreSQL + pgvector backend** (`rdagent/store/`, `db/migrations/`, `docker-compose.yml`): documents, versions, sections, windows, model identity, hashes, jurisdiction, tenants and access groups, incremental ingestion and deletion, audit. Row-level security per tenant and group. Exact search returns the same rankings as NumPy (524 of 524); HNSW (m=32, ef_construction=200) recall@10 0.99 on the real vectors (E13). Optional; nothing else needs it.
- **`--options` flag** on `rdagent.evals run`, to name a configuration without new code.

- **Pipelines:** systems named `retriever+answerer` (retrievers: structured, vector, hybrid, hybrid-rerank, and an oracle for diagnosis; answerers: evidence, grounded). The five original systems are unchanged; every system now reports 10 ranked results, with the first 5 identical to before.
- **Evidence answerer** (`structured+evidence`): declines when the question names a CFR part or section, standard, state or kind of policy the collection doesn't hold; cites passages within 60% of the top score, up to four. Test answer accuracy FDA 60.0% to 68.6% (21 to 24 of 35), insurance 34.8% to 52.2% (8 to 12 of 23). It no longer declines answerable questions, and it answers 8 of 9 test questions it should decline.
- **Grounded answerer** (`structured+grounded`): claims with verbatim quotes and passage ids, support levels, code-side claim verification, untrusted-passage handling, one repair call, one follow-up search, call budget and timeouts. Providers: Claude (Anthropic SDK) and Ollama.
- **Metrics:** recall@1/3/10, MRR, false-abstention and false-answer rates with counts, multi-doc accuracy, evidence document coverage, unsupported-claim rate, claims citing gold, per-stage latency, model calls, timeouts.
- **Adversarial cases** (`evals/adversarial/`, 18 questions outside the splits) and a planted-instruction probe (`scripts/adversarial.py`).
- **Tools:** `scripts/experiment.py` (dev variants with counts and both halves), `scripts/failure_analysis.py` (which stage lost each question).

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
