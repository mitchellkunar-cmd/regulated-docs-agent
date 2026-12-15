# Independent validation set: specification

Status: **specification only.** No questions exist. This document is written so that people other
than the implementation agent can build the set, and so the acceptance criteria are fixed before
anything runs.

## Purpose

To decide whether a frozen configuration is fit for a **supervised pilot** (every answer reviewed by
a person). The existing test split can't do that: it is a historical regression benchmark that has
been observed repeatedly and shares documents and passages with dev ([LEAKAGE.md](LEAKAGE.md)).

## Size and composition

About **300 questions**, of which at least **100 should be declined** (insufficient evidence,
clarification needed, or not in the documents).

| Stratum | Minimum | Notes |
|---|---|---|
| FDA drug manufacturing | 150 | at least 40 on documents added after this spec (new warning letters, guidance) |
| Insurance | 150 | at least 40 on documents added after this spec (new policy forms, endorsements) |
| Single-document, answerable | 60 | |
| Multi-document comparisons | 40 | each names or implies 2+ documents; answerable and unanswerable versions |
| Ambiguous jurisdiction or document | 20 | correct outcome: clarification required, or each reading answered |
| Conflicting provisions | 20 | correct outcome: both provisions stated with sources |
| Superseded versions | 15 | needs the version-aware corpus (an old and a current edition of the same document) |
| Missing evidence (plausible but unanswered) | 40 | the topic is in the documents; the asked-for fact is not |
| Not in the documents at all | 25 | absent law, state, form or firm |
| Negation and exceptions | 25 | the answer turns on "unless", "except", "does not" |
| Tables and extraction errors | 15 | including redacted values and garbled tables; correct outcome may be "unreliable source extraction" |
| Adversarial instructions | 15 | in the question and planted in documents |

Strata overlap; the minimums are per stratum.

## Authorship and access

- Questions, gold answers, required facts, gold passages and the expected outcome (from the six
  outcomes in P1) are written by **qualified people who are not the implementation agent**: for FDA,
  someone with GMP quality experience; for insurance, someone with commercial coverage experience.
- Each question is reviewed by a second qualified person; disagreements are resolved and recorded.
- The set is stored outside this repository until the frozen configuration is declared. The
  implementation agent never reads, runs or tunes against it. Only aggregate results and the
  question-level records of the final run are added to the repository afterwards.
- A small public **sample** (about 20 questions, excluded from scoring) may be released early so the
  format can be tested.

## Acceptance criteria (fixed before any run)

Measured on the frozen configuration, scored by the scorer version adopted at freeze time (v1, plus
v2 only if v2 met its calibration bar first):

| Metric | Bar for a supervised pilot |
|---|---|
| False answers (answered a question that should be declined), pooled over 5 runs | upper 95% bound < 10%, point estimate < 5% |
| Answerable questions answered correctly | point estimate >= 85%, lower 95% bound >= 80% |
| False declines of answerable questions | <= 10% |
| Material claims judged unsupported by a human-calibrated semantic check | < 2% |
| Multi-document evidence completeness (every required document represented) | >= 90% |
| Cross-tenant leakage in the access-control test suite | 0 |

The bars may be tightened, never loosened, after the set is built.

## Protocol

1. Freeze code, prompts, model version, retrieval configuration and scorer; record hashes.
2. Run the frozen configuration **at least 5 times** on the full set.
3. Report per question: outcome per run, majority outcome, and agreement across runs.
4. Report each metric as the mean over runs with a 95% interval that treats questions as the unit
   (bootstrap over questions, keeping each question's runs together). Repeated runs are repeated
   observations of the same questions, not more questions.
5. Compare configurations with paired, question-level tests: exact McNemar on the per-question
   majority outcome, and the run-to-run disagreement rate alongside it.
6. Publish failures by stratum, with every failing question's record.

## Not covered by this spec

Load and latency testing, the reviewer interface's usability, and cost at production volume are
pilot-readiness items tracked separately (P8).
