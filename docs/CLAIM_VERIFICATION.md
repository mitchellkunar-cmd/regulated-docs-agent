# Claim verification (P2)

**Status:** measured on a constructed benchmark; **no verifier has replaced the lexical gate yet**.
The answerer still accepts claims with the lexical checker (`verify.py`). Until a semantic gate is
adopted and validated on independent data, the project claims only that claims passed a *lexical*
support check, not that they are semantically grounded.

## Verifiers compared (`src/rdagent/answer/semantic.py`)

| Verifier | How | Runs |
|---|---|---|
| lexical | `verify.py`: every number and quoted string in the passage, ≥ 75% term coverage | local, no model |
| NLI | `cross-encoder/nli-deberta-v3-small` (Apache-2.0, quantized ONNX, 172.5 MB, CPU). Premise: the passage with a heading naming its document and section, in 2-sentence windows; supported if the best window's entailment ≥ threshold | local |
| hybrid | NLI, plus the lexical checker's number and quote checks (term coverage dropped, since it rejects paraphrases) | local |
| LLM | Claude Haiku 5.5, effort low, a separate prompt that sees only the passage(s) and the claim, never the question or the answer; passages wrapped in `<passage>` tags as data | API |

## Benchmark (`evals/claims/`)

There are 408 (passage, claim) items: 110 supported and 298 unsupported. Labels come from how each
item was made, not from any verifier. All passages are dev-split gold. Built by
`scripts/build_claim_benchmark.py`.

| Kind | Construction | Items |
|---|---|---|
| supported / verbatim | a sentence of the passage that carries a dev required fact | 64 |
| supported / attributed | the sentence with the right document, state or firm named | 27 |
| supported / paraphrase | hand-written rewording (`handwritten.yaml`) | 19 |
| unsupported / negation | "not" inserted or removed | 39 |
| unsupported / obligation | shall/must → may, may → must | 24 |
| unsupported / number | a quantity changed (citations and list numbers excluded) | 19 |
| unsupported / unit | days ↔ months ↔ years | 16 |
| unsupported / exception | an unless/except clause dropped | 6 |
| unsupported / entity | the warning letter attributed to another firm | 12 |
| unsupported / jurisdiction | the NY rule attributed to CA, or the reverse | 4 |
| unsupported / document | a flood-form clause attributed to another form; a regulation attributed to a warning letter | 38 |
| unsupported / inference | an unstated consequence appended (generated, plus hand-written) | 72 |
| unsupported / misleading | an authentic quotation inside a claim that reverses it | 64 |
| unsupported / condition | hand-written changes to a condition or limit | 4 |

The construction was audited. All 110 negation, obligation, number, unit and exception items were
read by hand. Five whose label was uncertain were excluded, and their ids and reasons are in the
builder. E18 split items by a hash of their id into a calibration half (window size and threshold
are chosen there) and an evaluation half (reported). That split leaked (see Results); E21 splits by
source passage instead.

**Limits of this benchmark.**

- It was written by the coding agent, not by independent annotators.
- Generated perturbations are simpler than real model errors. Appended inferences and reversed
  quotations are easy for any model to catch.
- A "document" item is unsupported *by its passage*, even where another form says the same thing.
  It tests attribution, not truth.

## Results (E18, re-split in E21)

**Denominators.** Every count below states its half. The earlier version of this section mixed
them: the headline table was the evaluation half (209 items), while the error-by-type list counted
all 408 items. Both are now labeled. Reproduce with `scripts/claim_denominators.py`
(`results/bench/claim_verification_denominators.json`).

**Split leakage (E21).** E18 split items by a hash of their own id. Items made from the same source
passage, often from the same sentence, landed in both halves:

- 38 of 39 source passages, and 58 of 64 source sentences, appear in both halves.
- 182 of 209 evaluation items have a related calibration item.

The calibration half therefore saw near-copies of the evaluation half, which flatters any setting
chosen on it (only the NLI window and threshold are). E21 re-splits by source passage
(`--split group`), with 0 shared passages. See `scripts/claim_benchmark_audit.py`
(`results/bench/claim_benchmark_audit.json`). The LLM and lexical verdicts do not depend on the split;
NLI's chosen setting does (window 2 on the hash split, window 1 on the grouped split, both at 0.99).

Unsupported accepted / supported rejected:

| Verifier | Hash split, calibration (148 / 51) | Hash split, evaluation (150 / 59) | **Grouped, calibration (151 / 56)** | **Grouped, evaluation (147 / 54)** | All 408 (298 / 110) |
|---|---|---|---|---|---|
| lexical (as deployed) | 116 / 4 | 109 / 5 | 118 / 6 | **107 / 3** | 225 / 9 |
| NLI (hash: window 2; grouped: window 1; threshold 0.99) | 7 / 21 | 7 / 28 | 6 / 26 | **6 / 22** | 14 / 49 (hash setting), 12 / 48 (grouped) |
| LLM (Haiku 5.5, low effort) | 2 / 2 | 3 / 7 | 3 / 2 | **2 / 7** | 5 / 9 |

The conclusion does not change without the leakage: on the grouped evaluation half, lexical accepts
107 of 147 unsupported claims (73%), NLI rejects 22 of 54 supported claims (41%), and the LLM verifier
accepts 2 of 147 (1%) and rejects 7 of 54 (13%).

Latency p50 / p95: lexical 0.5–0.9 / 1–2 ms; NLI 1.3–1.6 / 4.7–6.3 s on CPU; LLM 1.4 / 1.8 s. Cost:
lexical and NLI 0; LLM $0.073 for 408 claims ($0.00018 each). E21 reused the cached LLM verdicts
(`results/bench/claim_llm_cache.jsonl`) and spent nothing.

Accepted, by item type, **all 408 items** (NLI at the grouped split's setting):

| Type (label) | Items | lexical | NLI | LLM |
|---|---|---|---|---|
| verbatim (supported) | 64 | 64 | 19 | 57 |
| attributed (supported) | 27 | 27 | 25 | 26 |
| paraphrase (supported) | 19 | 10 | 18 | 18 |
| negation | 39 | 39 | 0 | 0 |
| obligation | 24 | 24 | 9 | 4 |
| number | 19 | 0 | 0 | 0 |
| unit | 16 | 16 | 0 | 0 |
| exception | 6 | 6 | 3 | 1 |
| entity | 12 | 7 | 0 | 0 |
| jurisdiction | 4 | 4 | 0 | 0 |
| document | 38 | 22 | 0 | 0 |
| inference | 72 | 41 | 0 | 0 |
| misleading | 64 | 64 | 0 | 0 |
| condition | 4 | 2 | 0 | 0 |

For supported types a higher count is better; for every other type, lower is better.

- **lexical.** It accepts every negation, obligation, unit, exception, jurisdiction and
  misleading-quotation item. It catches every changed number (0 of 19 accepted), its one strength.
- **NLI.** It catches nearly all perturbations but accepts 9 of 24 obligation changes. At threshold
  0.99 it rejects 45 of 64 *verbatim* sentences: the quantized small model is not confident enough on
  long regulatory sentences.
- **LLM.** It accepts 4 of 24 obligation changes and 1 of 6 exception drops. It rejects 7 of 64
  verbatim sentences, 1 of 27 attributed and 1 of 19 paraphrases.

The weak spot shared by NLI and the LLM, obligation and exception changes, is what the deterministic
modality signals target (`src/rdagent/answer/modality.py`, E22). Over all 408 items they flag:

- 18 of 24 obligation items;
- 37 of 39 negation items;
- 5 of 6 exception items;
- 86 of 298 unsupported items in all;
- 6 of 110 supported items (all paraphrases).

They are passed to the verifier as notes, never used as rejections
(`results/bench/modality_signals.json`).

The NLI window and threshold were chosen on the calibration half: windows of 1, 2 and 3 sentences,
each at thresholds 0.05 to 0.99. The rule is the lowest supported rejection among settings that
accept at most 5% of unsupported claims.

### The answerer's free-text sentences (E19)

The free-text answer field is not itself a claim. The sufficiency mode keeps only answer sentences
that pass the lexical check against the verified claims and cited passages. On the frozen E15 dev
runs that check drops 33 of 155 sentences. The LLM verifier judged those 33:

- **17 supported.** These are valid paraphrases the lexical check is too strict for.
- **16 not supported.** Most are inferences about the asker's situation ("four months exceeds that
  window, so...") or bare direct answers ("Yes.", "Partly.").

So the lexical sentence gate is right to drop about half of what it drops and wrong about the
other half. Cost: $0.010.

## Rejected or not adopted

- **The NLI verifier as the gate.** At the strict threshold it would reject nearly half of
  correctly supported claims. At threshold 0.5 it rejects only 10% of supported claims, but it
  accepts 31% of unsupported ones (calibration half, window 2). No threshold in between is usable
  either: 0.95 gives 18% accepted and 22% rejected. The first NLI attempt, whole-passage premises
  without a document heading, rejected 52 of 64 verbatim sentences and was replaced by windows
  with a heading.
- **The hybrid as the gate.** It is the same as NLI here, because the number check adds little
  when NLI already catches changed numbers.
- **Maximum contradiction over all passage windows (in scorer v2).** It flagged 43 of 73 recorded
  answers, nearly all of them correct. It was replaced by the contradiction score of the
  best-supporting window.

## The gate and the judge must differ

The review requires that one verifier is never both the acceptance gate and the sole judge:

- With the lexical gate (today), scorer v2 judges with NLI.
- If the LLM verifier becomes the gate, its judge must be something else: NLI, a different model
  family, or human labels.

The LLM verifier here is the same model family (Haiku 5.5) as the answerer. It shares only a
provider, not a prompt or any context, but it is not an independent model, and that is a known
limitation.

## Recommendation

- Use the LLM verifier as the claim and sentence gate in the next iteration. It adds about one
  extra call per claim, about $0.0002 and 1.4 s at p50, and calls can run in parallel per answer.
- Keep the lexical number and quote checks as a hard pre-filter, since they are free and catch
  changed numbers.
- Validate on the independent validation set (docs/VALIDATION_SPEC.md) before calling anything
  semantically grounded. On this benchmark it is measured, not validated.
