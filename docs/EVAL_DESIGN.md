# Evaluation design

This document explains how answers are measured, how results are traced and audited, and what each safeguard protects against. The code is in `src/rdagent/evals/`; the eval sets are in `evals/`.

## What we're trying to prevent

A regulated-documents assistant fails in ways an ordinary benchmark doesn't catch. Each safeguard below exists for one of these failures.

| Failure | Safeguard |
|---|---|
| A confident answer to a question the documents don't answer | Unanswerable questions are at least 12% of each set, and abstention is scored and gated |
| A right-sounding answer with no checkable source | An answer counts as correct only if it cites at least one gold passage |
| An answer key that drifts from the source text | Every required fact must appear word for word in a gold passage, checked in CI |
| A source document changes and old answers silently become wrong | Every cited passage is pinned by SHA-256; a changed passage fails verification until someone re-reads it and relocks |
| A wrong answer blamed on the wrong component | Retrieval (recall@5) and answering (facts, citations) are scored separately |
| A failed call quietly dropped from the results | A case that raises is recorded as an error and scored as wrong |
| An LLM judge that passes everything | The judge is trusted only after its agreement with human labels is measured as TPR and TNR, both at least 90% |
| A result nobody can reproduce | Every run records code commit, eval-set hash, corpus hash, system config hash and prices |
| Results edited after the fact, or the bar lowered quietly | A hash-chained audit ledger records each run, lock and baseline promotion |
| A change that makes things worse ships anyway | CI runs the baseline system and fails the build on any regression |

## The eval sets

Two domains, 113 questions:

| Domain | Questions | Single-doc | Multi-doc | Cross-reference | Table | Not in corpus |
|---|---|---|---|---|---|---|
| FDA drug manufacturing | 69 | 36 | 8 | 10 | 5 | 10 |
| Insurance | 44 | 20 | 6 | 6 | 5 | 7 |

Each case records:

- **The question,** written the way the scenario's quality, finance or risk team would ask it.
- **Category and difficulty.**
- **Gold citations:** passage ids such as `21-cfr-211#211.192`.
- **Required facts:** short phrases a correct answer must state. Each one appears word for word in a gold passage.
- **A gold answer,** for the LLM judge and for people reading the results.
- **Tags and notes,** for example where an answer naming extra correct examples shouldn't be penalized.

Categories:

- **single_doc:** one passage answers it.
- **multi_doc:** needs passages from two or more documents that don't cite each other, such as comparing two warning letters.
- **cross_reference:** one passage points to another by citation, and the answer needs both. For example, a warning letter cites 211.34 and the question asks what 211.34 requires.
- **table:** answered from structured content: schedules, limit tables, enumerated lists and definitions.
- **not_in_corpus:** the documents don't answer it. Several of these are traps: Lexia's expiry period is discussed in its letter but redacted, and "15 working days" appears in the corpus as a letter-response deadline, not as a Field Alert deadline.

## Scoring

All scores below are deterministic. They need no model, so a run on the same inputs gives the same numbers.

| Metric | Definition |
|---|---|
| Recall@5 | Share of gold passages in the top 5 retrieved. Exact passage match; a doc-level variant is also reported |
| Facts covered | Share of required facts in the answer, after normalizing case, whitespace, quotes and dashes |
| Citation precision and recall | Cited passages against gold passages |
| Abstention accuracy | Answered when answerable, declined when not |
| Answer accuracy | Answerable: not abstained, all facts covered, at least one gold passage cited. Unanswerable: abstained |
| p50 and p95 latency, cost per query | From the traces; cost uses the price table recorded in the run manifest |

Added in v0.4, reported in every run summary alongside the metrics above:

| Metric | Definition |
|---|---|
| Recall@1, @3, @10, MRR | Every system reports 10 ranked results; the first 5 are unchanged, so recall@5 is comparable with earlier runs |
| False-abstention rate | Answerable questions declined, over answerable questions (with the count) |
| False-answer rate | Questions to decline that were answered, over those questions (with the count) |
| Multi-doc answer accuracy | Answer accuracy on multi_doc questions only, with their count |
| Evidence document coverage | Share of the gold documents that at least one citation comes from |
| Unsupported-claim rate | For answers that state claims with their own citations: claims the scorer can't verify against the text they cite (see below), over all claims |
| Claims citing gold | Share of claims whose citations include a gold passage |
| Per-stage latency, model calls, timeouts | p50 of the retrieve, generate and verify spans; model calls and timeouts summed from traces |

**Claim verification** (`rdagent/answer/verify.py`) is deterministic and lexical. A claim is supported
when every number it states (digits or number words) and every quoted span appears in the title and
text of the passages it cites, and enough of its content words do (75%, or 50% when it carries a quote
found verbatim). It catches invented numbers, deadlines, amounts and quotes, and claims about things
the cited passage never mentions. It can't catch a claim that reuses the passage's words to say
something else, such as a flipped negation. The scorer runs it against the documents on disk,
independently of the system under test, so a system can't mark its own claims supported.

**Oracle evidence** (`oracle+<answerer>`) gives an answerer the gold passages first, followed by the
structured search results as distractors. It reads the answer key, so it is a diagnostic (how well
does the answer step use the right evidence?) and never a reported result.

Fact matching is strict. An answer that paraphrases a number ("two months" for "60 days") fails the fact check, which is why the semantic judge exists. Deterministic scores are the floor and the gate; the judge adds a semantic verdict on top once it is calibrated.

## The LLM judge

`judge.py` holds the calibration logic. The judge gives a binary pass or fail per answer against the gold answer and gold passages. It is used only after the calibration step:

1. Take answers from a real run, including some known-bad ones.
2. A person labels each one pass or fail.
3. The judge labels the same answers.
4. TPR (it passes what the person passed) and TNR (it fails what the person failed) must both reach 90%. A judge that passes everything has a TNR of 0 and is rejected, however high its accuracy looks.

**Status:** the calibration code and tests are in place. The labeled calibration set needs answers from the first model-backed run, so it doesn't exist yet. Until it does, the judge's verdicts are reported as uncalibrated and are not gated.

## Adversarial cases

`evals/adversarial/` holds 18 questions (8 FDA, 10 insurance) outside the dev and test splits:
invented references, missing evidence, conflicting provisions, an ambiguous jurisdiction, false
premises, renamed terms, a "not covered" answer, and instructions written into the question. They
follow the same rules (gold passages locked, facts word for word) and are checked by the test suite.
They are never used to tune. `scripts/adversarial.py` runs systems on them; with `--inject` it appends
an instruction to every retrieved passage and reports whether answers stay correct and whether the
planted text reaches the answer. The cases were written by the coding agent and haven't been
independently reviewed.

## Traces

Every question produces one trace: a tree of spans (`case`, then `retrieve` and `generate`, plus `judge` when used). Each span carries timings, inputs and outputs (query terms, retrieved passage ids and scores, the model, tokens and cost) and any exception. Field names follow the OpenTelemetry span model, so traces can be sent to an OTel backend without reshaping. Durations use a monotonic high-resolution timer.

## Run records

`python -m rdagent.evals run` writes `results/runs/<run_id>/`:

| File | Contents |
|---|---|
| `run.json` | Run id and times, git commit and whether the tree had uncommitted changes, Python version, system name with its full config and config hash, eval-set hash, corpus passages hash, lock hash, the price table, and SHA-256 of every other file in the run |
| `cases.jsonl` | One line per case: question, answer, citations, retrieved passages, scores, totals, trace id, and any error |
| `traces.jsonl` | One trace per case |
| `summary.json` | Overall scores, plus breakdowns by category and by difficulty |
| `report.md` | The same as tables, plus every failed case with its gold and retrieved passages |

## Audit ledger

`evals/audit/ledger.jsonl` is append-only. Each entry stores the SHA-256 of the entry before it, so editing, deleting or reordering any entry breaks the chain, and `python -m rdagent.evals audit` reports where. The harness refuses to append to a broken ledger.

Events recorded:

- `eval_set_locked`: an eval set's cited passages were pinned. Records which passages are new or changed.
- `eval_run`: a run finished. Records the run, system config, eval set, corpus and commit hashes, plus the headline scores.
- `baseline_promoted`: a run became the baseline the gate compares against. Records the reason and the run it replaces.

The ledger is tamper-evident, not tamper-proof: someone with write access could rewrite the whole chain. Committing it to git adds the second layer, because rewriting history is visible.

## Dev and test splits

`evals/splits.json` puts half of each question category in **dev** and half in **test**, ordered by a salted hash of the case id so nobody chooses where a question lands. Systems are tuned on dev only. Test is run once per release, after a system's settings are fixed, and recorded in the audit ledger. Questions added later get a split from their own hash (`split --add-new`), so existing questions never move between halves.

The split matters. In v0.2.0 the reranker led dev by 5 to 8 points and fell 16 points on FDA test. A dev-only report would have overstated it by that much.

Candidate changes are compared on dev first, with dev split into two halves (case ids sorted, alternating). A change must improve both halves to be adopted, and only an adopted change earns a test run. Rejected experiments are recorded too: v0.2.1 documents a stronger reranker that lost on dev and never touched test.

The both-halves rule guards against noise, not against fitting. A change written to fix specific dev misses (v0.3.0's synonyms) improves both halves almost by construction, so only test can show whether it generalizes. In v0.3.0 it didn't: dev rose 9 to 18 points and test recall didn't move.

## The regression gate

CI on every push:

1. Lints and runs the unit tests.
2. Verifies both eval sets against the committed corpus passages and locks, and verifies the audit ledger.
3. Runs the keyword systems (BM25 baseline, structured search) over the full sets.
4. Runs the semantic systems (vector, hybrid, hybrid-rerank) over the **dev split only**, so CI never computes held-out scores.
5. Checks each run against the floors in `evals/gates.yaml` and the promoted baseline in `evals/baselines/`.

The keyword systems are deterministic, so their tolerance is zero. A change in their scores means code, corpus or eval set changed, and a person has to review the run and promote it. The semantic systems run ONNX models in float32, which can rank slightly differently on another platform, so their tolerance is one question on the smaller dev set. Latency and cost are reported but not gated, because they depend on the machine.

## Commands

```bash
python -m rdagent.ingest                          # rebuild passages from the fetched corpus
python -m rdagent.evals verify                    # check both eval sets
python -m rdagent.evals lock --domain insurance   # re-pin passages after re-reading changed ones
python -m rdagent.evals run --system bm25-baseline --gate
python -m rdagent.evals run --system hybrid --split dev --gate
python -m rdagent.evals promote --run results/runs/<run_id> --reason "why"
python -m rdagent.evals compare RUN_A RUN_B       # two runs side by side, with the cases that changed
python -m rdagent.evals audit                     # verify the ledger
python scripts/experiment.py --reference structured+evidence 'structured+evidence(ratio-0.7)|{"extra_ratio": 0.7}' 
python scripts/failure_analysis.py results/runs/<run_id>   # which stage lost each question
python scripts/adversarial.py structured+evidence           # adversarial cases
python scripts/adversarial.py --inject structured+evidence  # planted-instruction probe
```

## Known limits

- **Required facts are strict string matches.** They prove grounding but miss paraphrases. The calibrated judge covers that.
- **One author wrote the eval set.** A second reviewer's agreement on a sample would show how reliable the answer key is, and that is planned.
- **Multi-doc "which letters" questions can't be exhaustive.** Where other letters would also be correct, the case notes say so and the judge is told not to penalize extra correct examples.
- **The test split is a historical regression benchmark.** It has been scored in 30 recorded runs and read case by case; 18 of 30 answerable FDA and 14 of 19 insurance test questions share a gold passage with dev ([LEAKAGE.md](LEAKAGE.md)). It detects regressions and dev overfitting; it can't certify a system. Independent validation is specified in [VALIDATION_SPEC.md](VALIDATION_SPEC.md).
- **Scorer versions.** Every reported number uses scorer v1 (`SCORER_VERSION` in `scoring.py`, recorded in each run manifest from 2026-12-15). v1 is frozen. A new scoring rule gets a new version, is adopted only after measured agreement with human labels, and never rescores historical runs.
- **"Unsupported claim" means failing the lexical checker** (numbers, verbatim quotes, term overlap). It is not semantic verification: a claim that flips a negation using the passage's own words passes it.
- **Lexical abstention doesn't generalize.** The reference check declines every dev question that names something absent and 1 of 9 test questions to decline (EXPERIMENTS E5).
- **Insurance includes one synthetic policy.** It covers losses the public documents don't, and every question about it is tagged `synthetic`, so results can be reported with and without it.
