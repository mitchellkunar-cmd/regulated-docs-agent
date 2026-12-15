# Architecture decision: freeze A, carry E into validation, defer further optimization

Status: **accepted, 2026-12-15 (phase 5).** This ends the broad architecture-optimization cycle. The
next change to the answering architecture is decided by the independent validation set
([VALIDATION_SPEC.md](VALIDATION_SPEC.md)), not by further development experiments.

## Decision

| | Configuration | Role |
|---|---|---|
| **A** | hybrid retrieval with the document title in each embedded window, then the grounded answerer on Claude Haiku 5.5 (E15), checked by the lexical claim checker | **default** |
| **E** | A plus batched semantic claim verification with modality signals, one repair call per rejected claim, the second-pass sufficiency judge and at most one follow-up search | **experimental candidate** for independent validation; not the default |

Both are frozen in [evals/candidates/](../evals/candidates/). Each file holds:

- the system name and options;
- the answerer's behavior config and its hash, including the hashes of the answering, verifier,
  repair and second-pass prompts;
- the model, effort, timeouts and call limits;
- the retriever's config and hash;
- the scorer version;
- the phase 4 runs that are the evidence.

`python scripts/freeze_candidates.py --check [--full]` rebuilds both from code and fails on any
difference. CI runs it.

## What is frozen

| Artifact | Where | Check |
|---|---|---|
| Candidate configurations A and E | `evals/candidates/A.json`, `E.json` | `scripts/freeze_candidates.py --check --full` |
| Pre-phase-4 baseline (18 runs, incl. the E15 test runs) | `results/frozen/2026-12-15/` | `scripts/freeze_baseline.py --name 2026-12-15 --check` |
| Phase 4 runs (60 runs: A ×3, B–D, E ×3 replay + 1 live, A + rewrites ×3, routing, oracle) | `results/frozen/2026-12-15-phase4/` | `--name 2026-12-15-phase4 --check` |
| Scoring rules | `rdagent/evals/scoring.py` (scorer v1); v2 not adopted ([SCORER_V2.md](SCORER_V2.md)) | the candidate files record the scorer version |
| Eval sets and their passage locks | `evals/*.yaml`, `evals/*.lock.json`, `evals/splits.json` | `python -m rdagent.evals verify` |
| Experiment records | hash-chained ledger `evals/audit/ledger.jsonl` | `python -m rdagent.evals audit` |

The held-out test split is **not rerun.** It is a historical regression benchmark that has been read
in every release since v0.2.0 ([LEAKAGE.md](LEAKAGE.md)).

## Deferred, on measured diminishing returns

None of these is ruled out for good. Each is deferred because the measurements so far show it would
not move the failures that remain, and running it now would be development-set tuning with no
independent check.

| Experiment | What was measured | Why it is deferred |
|---|---|---|
| Larger embedding models | E11: bge-base gains at most one question per domain on dev, only with title context, at 3.5× embedding time | the step from small to base bought ≤1 question; larger models were not downloaded |
| Rerankers | v0.2.0: ms-marco-MiniLM led dev by 5–8 points and fell behind on test; v0.2.1: jina-reranker worse on dev; E28: rerank-all lowered insurance evidence facts 39 → 31 of 46 | three attempts, no held gain |
| SPLADE / learned sparse retrieval | not run; needs a model download that was not approved | on dev, FDA evidence already holds 57 of 58 required facts (E28), and the persistent failures are answering failures (E27b) |
| Vector database work | E8, E13: pgvector exact search reproduces the in-memory rankings; HNSW finds 99% of the exact top 10. E14: in-memory search takes 0.25 s per question at 1M sections | the corpus is 607 passages; the database backend already exists for tenancy and access control, not for speed |
| Query rewriting / multi-query | E28: guarded rewrites raise insurance evidence facts 39 → 43 of 46; E28b: end-to-end mean 63.3 correct of 73, identical to A's 63.3; adv-ins-01 broke in all three runs | more evidence did not produce more correct answers |
| Stronger answering model | E26: Sonnet 5.5 on a fixed sample of 18 escalated questions scored 15 against Haiku's 16, at 11× the cost | no gain on the questions the triggers select |
| Evidence planning | E27: per-document and per-requirement planning move required facts in evidence by ±2 of 104 and lose a multi-document document | no clear gain |

**Where the remaining errors are.** Of A's 27 answerable misses across three development runs, 22
had every gold passage in the evidence. The 6 questions A missed in every run are still wrong when
the gold passages are forced in (E27b). For these observed development failures, the bottleneck is
answer completeness, not retrieval. That is a finding about 73 questions written by one author. It
is not a claim that retrieval is solved, and the validation set may show otherwise.

## What reopens a deferred experiment

- The validation set shows a failure class the experiment addresses. For example, missing gold
  passages on more than a small share of answerable misses would reopen retrieval work.
- A new document collection with different structure, such as long policy forms or scanned tables.
- A cost or latency requirement that A or E does not meet.

Any reopened experiment runs against a **new** frozen candidate, compared with A and E by the paired,
question-clustered analysis in `scripts/validation_analysis.py`.
