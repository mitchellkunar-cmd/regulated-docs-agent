# Scorer v2 (P3): draft, not adopted

v1 (`src/rdagent/evals/scoring.py`, `SCORER_VERSION = "v1"`) is frozen and remains the reported
scorer. Every number in the README and reports uses it. v2 (`src/rdagent/evals/scoring_v2.py`,
`v2-draft`) scores the same recorded answers read-only and writes to separate files. No historical
score has been changed.

## Components

| Component | v2 rule | v1 equivalent |
|---|---|---|
| decision | declined / clarified / answered vs. whether the documents answer it; a clarification is not a definitive answer | abstained or not |
| fact coverage | verbatim, or the judge finds the answer entails the gold sentence carrying the fact **and** every number in the fact is in the answer | verbatim only |
| claim entailment | share of claims the judge finds supported by their cited passages | lexical claim check (reported, not scored) |
| citation relevance | share of citations that are gold or that the judge finds supporting a claim | gold citation required |
| citation authority | a cited passage comes from a gold document | — |
| contradiction | an answer sentence the judge finds contradicted (≥ 0.95) by the gold passage window that best supports it | — |
| conditions / exceptions | a gold sentence's unless/except/provided/if clause that the answer doesn't mention (reported, not a gate) | — |

**v2 correct (answerable)** means all of the following: answered, every fact covered, no
contradiction, and at least one citation that is gold or supports a claim. **v2 correct (to
decline)** means the answer is not definitive.

**Judge.** The NLI verifier (window 2, threshold 0.99, calibrated in E18). The answerer's gate is
lexical, so the judge is not the gate.

## Results on the frozen E15 dev and adversarial runs (73 answers, E20)

| | v1 correct | v1 wrong |
|---|---|---|
| v2 correct | 60 | 0 |
| v2 wrong | 5 | 8 |

- **v2 recovered none of v1's 8 failures.** All 7 missing facts stayed missing, including
  adv-ins-07, a correct paraphrase that v1 fails. At threshold 0.99 the NLI judge rejects about half
  of supported statements (E18), so semantic coverage never fires.
- **v2 failed 5 answers v1 passed** (fda-008, ins-017, adv-fda-06, adv-ins-01, adv-ins-10), each for
  a "contradicted" sentence. All five have every required fact verbatim. These look like judge
  errors, but that is unconfirmed until a person labels them.
- **No conditions flagged as omitted:** 0 of 73.
- **Rejected first version:** maximum contradiction over all gold windows flagged 43 of 73.

**Conclusion.** With a small local NLI judge, v2 is not better than v1. The structure is in place,
but the judge is the weak part. The claim benchmark suggests the LLM verifier would be a better
judge: 2% unsupported accepted and 12% supported rejected (E18). Using it needs about 5–10 calls
per answer, roughly $0.002 per answer at Haiku prices, and it must not also be the gate.

## Calibration sheet

`evals/scorer_calibration/sheet.csv` (43 rows) holds:

- every v1/v2 disagreement (5);
- every answer both fail (8), which is where v1's false rejections are (adv-ins-07 among them);
- 30 answers both pass, drawn with a fixed seed so agreement isn't measured only on hard cases.

The columns are the question, gold answer, required facts, the system's answer, citations, the v1
and v2 verdicts with reasons, and empty `human_correct` and `human_notes` columns. v1's false
acceptances, if any, are among the both-pass rows. A person deciding "correct" from the source
documents will find them.

    python scripts/scorer_calibration.py --agreement   # once human_correct is filled (yes/no)

This prints, for v1 and for v2, agreement with the human label, Cohen's kappa, and how many
answers each accepts that the human rejects and the reverse. The script refuses to overwrite a
sheet that already has human labels.

**Adoption criteria (fixed now, before labels).** v2 replaces v1 only if, on at least 100
human-labeled answers that include the validation set's (docs/VALIDATION_SPEC.md):

- kappa vs. humans ≥ 0.8;
- v2 accepts no more human-rejected answers than v1 does;
- v2 rejects fewer human-accepted answers than v1 does.

## Next

1. Swap the judge for the LLM verifier, keeping lexical as the gate.
2. Have a person label the sheet. Extend it to 100+ answers, including the independent
   validation set.
3. Report v1 and v2 side by side until the adoption criteria are met.
