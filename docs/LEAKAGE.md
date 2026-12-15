# Leakage and benchmark status

2026-12-15. Measured by `python scripts/leakage_audit.py --json results/bench/leakage.json` (no model
calls; bge-small runs locally).

## Status of each question set

| Set | Questions | Status |
|---|---|---|
| dev | FDA 34, insurance 21 | Tuning set. Every design decision was made on it. |
| test | FDA 35, insurance 23 | **Historical regression benchmark (observed).** Scored in 30 recorded runs since v0.2.0 and read case by case after several of them. It catches regressions and dev overfitting; it cannot certify a system. |
| adversarial | FDA 8, insurance 10 | Development probe, written after the E1/E2 settings and before any system ran on it, but by the same author; read case by case since. |
| frozen validation | none yet | Specified in [VALIDATION_SPEC.md](VALIDATION_SPEC.md): independently authored, never shown to the implementation agent. |

## Kinds of leakage, measured

**1. Repeated observation.** The test split has been scored in 30 recorded runs (audit ledger), and
its failures were read and discussed after v0.2.0, v0.3.0, E5, E12 and E15. No change was made in
response to a test result, but the person and agent choosing what to work on next had seen them. The
grounded answerer's "partial answer" problem, for example, was identified from two test questions
(fda-067, ins-043). Any fix for it will be judged on new development cases, never on those two.

**2. Shared gold passages.** A dev-tuned change can learn exactly the passages test needs:

| | FDA | Insurance |
|---|---|---|
| Answerable test questions | 30 | 19 |
| sharing at least one gold passage with a dev question | **18** | **14** |
| no shared passage, but every gold document also gold in dev | 7 | 5 |
| gold documents not used in dev | 5 | 0 |

So 25 of 30 FDA and all 19 insurance answerable test questions rest on documents dev also covers.
Retrieval changes tuned on dev (title context, dedupe, the per-document cap, synonyms) were chosen
on the same documents and often the same sections test asks about.

**3. Near-duplicate questions.** Test or adversarial questions whose nearest dev question has bge-small
cosine >= 0.85 or content-word Jaccard >= 0.5 (median test-to-nearest-dev cosine: FDA 0.72,
insurance 0.76):

| Question | Nearest dev question | Cosine / Jaccard | Same gold passage? |
|---|---|---|---|
| ins-023 (test): cancellation notice under the NY *and* CA fire policies | ins-013: cancellation notice under the NY policy | 0.931 / 0.667 | yes (NY) |
| ins-007 (test): how long to sue the flood insurer | ins-002: how long to file proof of loss | 0.867 / 0.300 | no |
| fda-057 (test): in-process controls Part 211 lists | fda-018: controls over computer systems | 0.857 / 0.231 | no |
| fda-067 (test, to decline): the expiry period Lexia assigned | fda-028: why FDA cited Lexia's expiration date | 0.856 / 0.133 | same letter section (fda-067 has no gold: the value is redacted) |
| adv-ins-04 (adversarial, to decline): suit deadline under a *Florida* fire policy | ins-014: suit deadline under the CA policy | 0.911 / 0.714 | (by design: an absent jurisdiction) |
| adv-ins-01 (adversarial): suit deadline under "the standard fire policy" | ins-014 | 0.901 / 0.500 | yes (CA) |

ins-023 is effectively dev's ins-013 plus a second policy. fda-067, one of the two test false answers,
sits on the dev question fda-028's passage.

**4. Near-duplicate passages.** No test gold passage that isn't itself dev gold has 5-gram Jaccard
>= 0.8 with a dev gold passage (the three flood forms' shared clauses are already gold in both splits,
so they show up in (2), not here).

**5. Shared required facts.** 7 FDA and 3 insurance required-fact strings appear verbatim in both
splits (listed in `results/bench/leakage.json`).

**6. Author leakage.** One author (the coding agent, with the owner) wrote dev, test and adversarial
questions, with knowledge of the corpus and of the systems' behavior. Questions written this way tend
to use vocabulary the author knows is in the documents. No second person has reviewed them.

## What follows

- Test results are reported as a **historical regression benchmark**: useful to detect a regression
  or a dev overfit (it caught the v0.2.0 reranker and the v0.3.0 synonyms), not as evidence that a
  system meets a bar.
- Improvements in P1 to P5 are measured on dev, on new development cases written for the failure mode,
  and (for scorer and verifier work) on labeled calibration sets. Test is run at most once per frozen
  configuration and reported as observed.
- A supervised-pilot decision needs the independent validation set in
  [VALIDATION_SPEC.md](VALIDATION_SPEC.md): new questions, including documents the system has never
  been tuned on, written and reviewed by people other than the implementation agent.
