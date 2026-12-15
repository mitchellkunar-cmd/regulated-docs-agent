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
builder. Items are split by a hash of their id into a calibration half (window size and threshold
are chosen there) and an evaluation half (reported).

**Limits of this benchmark.**

- It was written by the coding agent, not by independent annotators.
- Generated perturbations are simpler than real model errors. Appended inferences and reversed
  quotations are easy for any model to catch.
- A "document" item is unsupported *by its passage*, even where another form says the same thing.
  It tests attribution, not truth.

## Results (`results/bench/claim_verifiers.json`, E18)

Evaluation half: 150 unsupported, 59 supported.

| Verifier | Unsupported accepted | Supported rejected | Latency p50 / p95 | Cost |
|---|---|---|---|---|
| lexical (as deployed) | **109/150 (73%)** | 5/59 (8%) | 0.5 / 1 ms | 0 |
| NLI (window 2, threshold 0.99) | 7/150 (5%) | **28/59 (47%)** | 1.6 / 4.7 s | 0 |
| hybrid | 6/150 (4%) | 28/59 (47%) | 1.6 / 4.7 s | 0 |
| LLM (Haiku 5.5, low effort) | **3/150 (2%)** | **7/59 (12%)** | 1.4 / 1.8 s | $0.073 for 408 claims ($0.00018 each) |

Errors by item type, across all 408:

- **lexical.** It accepts every negation (39/39), obligation (24/24), unit (16/16), exception
  (6/6), entity (12/12) and misleading-quotation (64/64) item. It catches every changed number
  (0/19 accepted), its one strength.
- **NLI.** It catches nearly all perturbations. It accepts 6 of 24 obligation changes (may ↔ must
  is subtle to a small model). To stay at about 5% unsupported acceptance it needs a threshold of
  0.99, which rejects 45 of 64 *verbatim* sentences. The quantized small model is not confident
  enough on long regulatory sentences.
- **LLM.** It accepts 4 of 24 obligation changes and 1 of 6 exception drops. It rejects 7 of 64
  verbatim sentences, 1 of 27 attributed and 1 of 19 paraphrases.

Window size and threshold were chosen on the calibration half: windows of 1, 2 and 3 sentences,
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
