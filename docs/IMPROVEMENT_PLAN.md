# Improvement plan (living document)

Started 2026-12-13. This file and `docs/EXPERIMENTS.md` hold the state of the accuracy work, so it can
resume after an interruption. Update the status column as work lands.

## Ground rules

- Tune on the **dev** split only. Test results from v0.2.0 and v0.3.0 have been seen, so they are
  observed benchmarks, not pristine validation. A fresh, independently reviewed held-out set is
  needed for a clean final number (see "Open items").
- No question-specific rules, no edits to scoring criteria to raise numbers, no removed questions.
- Report counts with percentages. One dev question moves recall by 3 to 6 points.
- No external API calls or model downloads without Mitch's approval. No pushes without approval.
  Commits stay local.
- Every experiment gets an entry in `docs/EXPERIMENTS.md`; harness runs are recorded in the audit
  ledger as usual.

## Status

Updated 2026-12-14. Results for each item are in `docs/EXPERIMENTS.md` (E0 to E10) and the summary in
`docs/IMPROVEMENT_REPORT.md`.

| # | Work item | Status |
|---|---|---|
| 1 | Failure analysis on run records: which stage loses each question | done (E0, `scripts/failure_analysis.py`) |
| 2 | Harness metrics: recall@1/3/10, MRR, false-answer and false-abstention rates, multi-doc accuracy, evidence coverage, claim support, per-stage latency, model calls, timeouts | done (`rdagent/evals/scoring.py`, `report.py`, `trace.py`) |
| 3 | Oracle-context experiment: answerer given the gold passages | done (E1: FDA 31/34, insurance 21/21 on dev) |
| 4 | Answer-step fixes that need no model (evidence selection, citations, reference check) | done (E1, E2; `rdagent/answer/extractive.py`, `references.py`) |
| 5 | Multi-document retrieval | probed, nothing adopted (E3: score ordering lost 4 dev cases; document-scoped IDF doesn't reach the gold) |
| 6 | Evidence-sufficiency abstention | lexical part done (reference check); it doesn't generalize (E5: 1 of 9 test declines). The sufficiency judgment is in the grounded answerer, unmeasured until item 9 |
| 7 | Model-provider abstraction and a grounded model-backed answerer | built and unit-tested with a scripted provider (`rdagent/answer/providers.py`, `grounded.py`, `verify.py`); not yet run against a model |
| 8 | Adversarial tests | done for the deterministic systems (E4; `evals/adversarial/`, `scripts/adversarial.py`); model runs wait on item 9 |
| 9 | Model-backed evaluation runs | blocked: needs approval for API spend or a local model download |
| 10 | LLM judge calibration against human verdicts | blocked: needs model answers and a human reviewer |
| 11 | Retrieval engine: inverted-index BM25, top-k selection, persistent indexes, incremental embedding cache | done, rankings identical (E6) |
| 12 | Selection ablations: dedupe, per-document cap, allocation, neighbors, metadata prefilter | done (E7): not the cause of multi-document losses on dev; boost prefilter available |
| 13 | Chunking and contextual embeddings | done (E9): title context helps both domains; definitions help insurance only |
| 13b | Stronger embedding models | in progress (E11) |
| 14 | Optional PostgreSQL + pgvector backend: versions, provenance, tenants, row-level security, audit | done, exact search equivalent (E8, `docs/STORAGE.md`); approximate search and scale benchmarks in progress |
| 15 | A cross-encoder relevance score as a sufficiency signal | probed on dev, not adopted (E10) |

## Open items for Mitch

- Approval to run a model: either an API key with a spending cap (estimated in `docs/EXPERIMENTS.md`
  before any run), or a local model download (name and size stated before downloading).
- A second reviewer for the judge calibration sample and for a new held-out question set.
