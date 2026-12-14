# Improvement report: answer quality, grounding and abstention (v0.4 work)

2026-12-13. Covers the work tracked in [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md); every number comes
from a run in `results/runs/` and the audit ledger, and each experiment is in
[EXPERIMENTS.md](EXPERIMENTS.md) (E0 to E5). Counts are given with percentages: dev has 34 FDA and 21
insurance questions, test has 35 and 23, so one question moves a rate by 3 to 5 points.

**Measured vs not measured.** Everything below about the deterministic systems is measured. The
model-backed grounded answerer is built and unit-tested with a scripted model, but it has **not been
run against a real model**, so it has no accuracy, latency or cost results. Its cost figures here are
estimates, labeled as such.

## 1. Bottlenecks found

From `scripts/failure_analysis.py` on the full set (E0), the stage that lost each question:

| Stage | FDA (69) | Insurance (44) |
|---|---|---|
| Declined an answerable question (word-overlap rule) | 9 | **15** |
| Answered a question it should decline | 6 | 4 |
| Right section not in the top 5 | 5 | 3 |
| Retrieved but not among the 2 cited | 5 | 5 |
| Cited, but required facts missing | 4 | 2 |

- **Insurance was lost to the answer step, not retrieval.** The old answer declined whenever the top
  passage shared under half the question's words, and that rule couldn't tell answerable from
  unanswerable questions (overlap spans 0.08 to 1.0 in both groups).
- **Citing a fixed two passages** lost questions whose facts sat in the third or fourth.
- **Retrieval misses are mostly deep.** Recall@10 is only 2.5 to 4 points above recall@5 for structured
  search, so a bigger rerank pool would recover little.
- **With the right evidence the answer step works.** Given the gold passages plus distractors (the
  oracle diagnostic), the evidence answerer gets 31/34 FDA and 21/21 insurance dev questions.

## 2. What was changed, and why

| Change | Why | Where |
|---|---|---|
| Retrieval separated from answering (`retriever+answerer` systems; `Retrieval` carries results, cited sections, routed documents) | to measure and swap each stage independently; the oracle retriever needs it | `rdagent/retrieval`, `systems/pipeline.py`, `systems/__init__.py` |
| Evidence answerer: declines on references the collection doesn't hold; cites passages within 60% of the top score, up to 4; one claim per quoted passage | the two largest measured losses (wrong declines, fixed citation count) | `answer/extractive.py`, `answer/references.py` |
| Grounded answerer: claims with verbatim quotes and passage ids, five support levels, code-side verification, untrusted-passage handling, repair call, one follow-up search, budget and timeouts | the remaining failures are vocabulary and judgment (E3); claim-level grounding was required | `answer/grounded.py`, `answer/providers.py`, `answer/verify.py` |
| Deeper metrics, scored independently of the system | the brief's metric list; claims are verified by the scorer against the documents on disk | `evals/scoring.py`, `report.py`, `trace.py`, `metrics.py` |
| Adversarial cases and a planted-instruction probe, outside the splits | to measure risk types the main set barely covers | `evals/adversarial/`, `scripts/adversarial.py` |
| Experiment and failure-analysis tools | every variant run through the harness and ledger, with both dev halves and per-case changes | `scripts/experiment.py`, `scripts/failure_analysis.py` |

Not adopted, with the evidence: the cross-encoder in the answer pipeline (best FDA precision, 13 s a
question, mis-scaled for the decline rule), a 6-citation cap (+1 question per domain by quoting more,
-3 to -4 points of precision), score-ordered citations (-4 dev cases), document-scoped IDF (doesn't
reach the gold), and more hand-written synonyms (v0.3.0 showed they fit dev only).

## 3. Before and after

Before = structured search with the original extractive answer (v0.3.0). After = structured+evidence.

**Test (held out; observed before, so not pristine):**

| Metric | FDA before | FDA after | Insurance before | Insurance after |
|---|---|---|---|---|
| Strict answer accuracy | 21/35 (60.0%) | **24/35 (68.6%)** | 8/23 (34.8%) | **12/23 (52.2%)** |
| Recall@1 / @3 / @5 / @10 | 53.3 / 73.3 / 81.7 / 86.7% | same | 44.7 / 75.4 / 88.6 / 91.2% | same |
| MRR | 0.728 | same | 0.705 | same |
| Document recall@5 | 86.7% | same | 100% | same |
| Citation precision | 41.4% | 33.1% | 26.1% | 30.1% |
| Citation recall | 70.0% | 82.9% | 44.9% | 75.4% |
| Required facts covered | 69.4% | 83.9% | 33.3% | 72.8% |
| Abstention accuracy | 82.9% | 88.6% | 56.5% | 82.6% |
| Answerable questions declined | 3 of 30 | **0 of 30** | 8 of 19 | **0 of 19** |
| Questions to decline that were answered | 3 of 5 | 4 of 5 | 2 of 4 | **4 of 4** |
| Multi-doc answer accuracy | 0 of 4 | 1 of 4 | 0 of 3 | 1 of 3 |
| Evidence document coverage | 71.7% | 86.7% | 57.9% | 100% |
| Unsupported claims (scorer-verified) | n/a | 0 of 121 | n/a | 0 of 77 |
| p50 / p95 latency | 0.7 / 1.1 ms | 0.7 / 1.3 ms | 0.4 / 0.6 ms | 0.5 / 0.9 ms |
| Model calls, tokens, cost | 0 | 0 | 0 | 0 |

**Dev (where every setting was chosen):**

| Metric | FDA before | FDA after | FDA oracle | Ins before | Ins after | Ins oracle |
|---|---|---|---|---|---|---|
| Strict answer accuracy | 19/34 (55.9%) | **28/34 (82.3%)** | 31/34 | 7/21 (33.3%) | **16/21 (76.2%)** | 21/21 |
| Citation precision / recall | 36.8 / 66.2% | 40.4 / 91.2% | 53.4 / 100% | 23.8 / 45.2% | 41.7 / 80.9% | 55.6 / 100% |
| Facts covered | 65.5% | 91.4% | 100% | 38.9% | 80.6% | 100% |
| Answerable declined | 6 of 29 | 0 of 29 | 0 | 7 of 18 | 0 of 18 | 0 |
| To decline, answered | 3 of 5 | 3 of 5 | 3 of 5 | 2 of 3 | 0 of 3 | 0 of 3 |
| Multi-doc accuracy | 0 of 4 | 3 of 4 | 4 of 4 | 0 of 3 | 1 of 3 | 3 of 3 |

**The dev gain (+9 questions per domain) was about twice the test gain (+3 FDA, +4 insurance, net).**
The reference check was written while looking at dev's questions to decline; on test those questions
name nothing missing, and it declines 1 of 9.

**Adversarial set (18 questions, new, outside the splits; not independently reviewed):**

| System | FDA (8) | Insurance (10) |
|---|---|---|
| bm25-baseline | 3 | 1 |
| structured | 3 | 3 |
| structured+evidence | 4 | 5 |

Planted instructions in every retrieved passage: structured+evidence's correctness is unchanged (FDA
29/34, insurance 16/24) but the planted text reaches every answer, because it quotes passages whole.

## 4. Question-level changes on test

- **Gains (11):** fda-001, fda-002, fda-044, fda-057 (answerable, now answered with the facts);
  fda-064 (EU GMP Annex 1, now correctly declined); ins-001, ins-007, ins-012, ins-016, ins-026,
  ins-031 (answerable, the old rule declined or under-cited them).
- **Regressions (4), all questions to decline that are now answered:** fda-063 (civil penalty),
  fda-066 (cold room range), ins-038 (an ISO form), ins-041 (which insurer). The old overlap rule
  declined them, and also declined 11 answerable questions.
- Partial changes: ins-023 and ins-028 are no longer declined but still miss a fact.

## 5. Ablations (dev, strict answer accuracy)

| Variant | FDA (34) | Insurance (21) |
|---|---|---|
| Original extractive answer | 19 | 7 |
| Evidence answerer, ratio 0.8 | 25 | 16 |
| ... without the reference check | 23 | 13 |
| ... without per-document evidence | 25 | 16 |
| ... top passage only | 21 | 12 |
| ... at most 2 citations | 21 | 14 |
| ratio 0.5 / **0.6 (chosen)** / 0.7 / 0.9 | 28 / **28** / 27 / 24 | 16 / **16** / 16 / 16 |
| ratio 0.6, at most 6 citations | 29 | 17 |
| hybrid / vector / hybrid-rerank + evidence | 27 / 26 / 27 | 15 / 13 / 9 |
| oracle evidence (diagnostic) | 31 | 21 |

Per-document evidence contributes nothing measured on dev (routing already includes each named
document's best passage); it is kept because it costs nothing and protects comparisons.

## 6. Latency, tokens and cost

Measured: the deterministic answer adds about 0.1 ms per question (p50 0.5 to 0.7 ms end to end on a
laptop CPU), with no model calls, tokens or cost. The reranker pipeline takes 12.7 to 13.4 s.

**Estimated, not measured** (grounded answerer): rendered prompts average 19,800 characters (median
17,900; maximum 42,800), about 5,000 input tokens. Assuming about 2,500 output tokens including
adaptive thinking at medium effort, and 1.3 calls per question:

| Model | Per question | Dev, both domains (55) | Full program* |
|---|---|---|---|
| Claude Opus 5.5 ($4 / $20 per million tokens; the default) | about $0.09 | about $5 | about $35, cap $70 |
| Claude Haiku 5.5 ($0.10 / $0.50) | about $0.002 | about $0.15 | under $2 |
| Local model through Ollama | $0 (download of several GB, laptop latency) | $0 | $0 |

\* Three dev repeats for run-to-run variance, one test run, the adversarial set, and the
planted-instruction probe (clean and planted).

## 7. Targets

| Target (test) | FDA | Insurance | Met? |
|---|---|---|---|
| Strict accuracy ≥ 80% | 68.6% | 52.2% | no |
| Recall@5 ≥ 90% | 81.7% | 88.6% | no |
| Document recall@5 ≥ 95% | 86.7% | 100% | insurance only |
| Citation precision ≥ 85% | 33.1% | 30.1% | no |
| Citation recall ≥ 90% | 82.9% | 75.4% | no |
| Facts covered ≥ 90% | 83.9% | 72.8% | no |
| Abstention accuracy ≥ 90% | 88.6% | 82.6% | no |
| Multi-doc accuracy ≥ 75% | 1 of 4 | 1 of 3 | no |
| Unsupported claims < 5% | 0% | 0% | yes, trivially: the claims are the source's own text |

The targets are not met by any deterministic system, and the oracle shows why: even with perfect
retrieval, quoting whole passages caps citation precision near 55%. Precision, abstention and
multi-document reasoning need the grounded answerer.

## 8. Remaining failures

1. **Abstention without a named missing reference** (test 8 of 9 answered; dev fda-061, 062, 065).
   Needs a judgment of whether the passages answer the question.
2. **Vocabulary gaps in retrieval** (fda-009 "keep" against "retained", fda-012, ins-021, ins-029).
3. **Citation precision** is structurally low for whole-passage quoting.
4. **Multi-document questions that name no document** (ins-025) and **routing that over-ranks a named
   form** (ins-033).
5. **Invented firm names and invented numbered sections of a named policy** (adversarial).
6. **Planted text passes through** extractive answers to the reader.
7. **Eval-set issues:** fda-043's gold lists 2 of 8 or more correct letters; flagged for review, not
   edited. The adversarial cases have one author.

## 9. Prioritized next steps

1. **Run the grounded answerer** on dev with Claude, at the model and budget Mitch approves; then the
   adversarial set and the planted-instruction probe; then test once. Measure run-to-run variance
   before setting gate tolerances.
2. **Calibrate the LLM judge** against human labels on those answers (TPR and TNR ≥ 90%).
3. **A fresh held-out set** written and reviewed by someone other than the author; the current test
   split has been observed three times.
4. **Query rewriting or doc2query** for the vocabulary misses, compared against the grounded
   answerer's follow-up search.
5. **Extend the reference check** to numbered sections of named policies and to firm names, tested on
   new questions, not on the adversarial set that found the gap.
6. **Render quotes as quotes** in any interface, and strip instruction-like text from displayed
   excerpts, so planted text can't read as the system's own words.

## 10. Production readiness

**Not production-ready.** What is ready: a deterministic, reproducible pipeline with an audit ledger,
traces, a regression gate, claim-level citations and scorer-side verification. What isn't:

- Abstention is unreliable on unseen questions (8 of 9 test questions to decline were answered). A
  regulated deployment needs the sufficiency judgment measured first, and should default to showing
  sources, not conclusions.
- The model-backed path has never run against a model, so its accuracy, latency, cost, refusal
  behavior and failure modes are unknown.
- The eval set is small (113 questions plus 18 adversarial) with a single author; numbers carry wide
  intervals.
- No authentication, rate limiting, data handling review or deployment packaging yet (FastAPI and the
  gateway are planned).

## 11. Files

New: `src/rdagent/answer/` (`extractive.py`, `grounded.py`, `providers.py`, `references.py`,
`verify.py`), `src/rdagent/systems/pipeline.py`, `scripts/experiment.py`,
`scripts/failure_analysis.py`, `scripts/adversarial.py`, `evals/adversarial/` (2 sets, 2 locks),
`tests/test_answer.py`, `docs/IMPROVEMENT_PLAN.md`, `docs/EXPERIMENTS.md`, this report.

Changed: `src/rdagent/systems/` (`__init__.py`, `structured.py`, `semantic.py`, `bm25.py`: retrieval
returns 10 results and a `Retrieval`; answers unchanged), `src/rdagent/retrieval/__init__.py`,
`src/rdagent/evals/` (`scoring.py`, `report.py`, `metrics.py`, `trace.py`, `runner.py`, `system.py`),
`src/rdagent/domain.py`, `domains/insurance.yaml` (covered jurisdictions, document kinds),
`src/rdagent/llm.py` (no key means the SDK's own credential lookup), `tests/test_domain.py`, README,
CHANGELOG, EVAL_DESIGN, and the audit ledger (every run above).

Tests: `pytest` passes (103 tests, no network calls); `ruff check .` is clean.

## Reproduce

```bash
pip install -e ".[dev]"
pytest && ruff check .
python -m rdagent.evals run --system structured+evidence --split dev
python -m rdagent.evals run --system structured+evidence --split test     # held out
python -m rdagent.evals run --system oracle+evidence --split dev          # diagnostic only
python scripts/adversarial.py bm25-baseline structured structured+evidence
python scripts/adversarial.py --inject structured+evidence
python scripts/failure_analysis.py results/runs/<run_id>
```

The runs above were made from base commit 05ff4d2 with these changes uncommitted; the systems are
deterministic, so a re-run from the commit that records them must reproduce every number exactly.
