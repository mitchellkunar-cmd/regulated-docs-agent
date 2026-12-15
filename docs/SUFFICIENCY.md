# Evidence sufficiency (P1)

**Status:** an option (`grounded(sufficiency)`, `"sufficiency": true`), **not the default**. The
policy is frozen as of E17. On ordinary dev questions it declines more answerable questions than
the v1 answerer does. See "Results" below.

## What it does

A definitive answer is returned only when every core requirement of the question is established by
a claim that survived verification. Each answer gets one of six outcomes:

| Outcome | Meaning | Declines? |
|---|---|---|
| `supported` | every core requirement established | no |
| `supported_with_limitations` | every core requirement established; secondary parts missing | no |
| `clarification_required` | the question has more than one reading; each reading's evidence is shown | no (nothing definitive is asserted) |
| `conflicting_evidence` | the documents give different answers | no (both are shown) |
| `insufficient_evidence` | a core requirement is not established | yes |
| `unreliable_extraction` | the needed text is redacted, garbled or unreadable | yes |

Requirements come from two places:

- **The plan** (`rdagent/answer/requirements.py`, deterministic). It always includes the main ask. It
  adds a value requirement when the question asks for a value (a date, duration, rate, count, amount
  or quantity, read from the question's form), and a per-document requirement only when the
  question explicitly compares documents ("compare", "differ", "the same as"...).
- **The model's own requirements** (`requirements` in the v2 schema). Each one is core or secondary,
  with a status and the indexes of the claims that establish it. A requirement counts as
  established only through a claim that survived verification.

The policy is `rdagent/answer/sufficiency.py::decide`. Its order is:

1. No verified claim → `insufficient_evidence`, or `unreliable_extraction` if the model reported an
   extraction issue.
2. Collect unmet core requirements: model requirements that aren't established, a value of the
   asked-for type that no verified claim states (a redaction marker in the evidence makes this an
   extraction issue), and compared documents that no verified claim cites.
3. Ambiguous question (with verified claims, no extraction issue) → `clarification_required`. This
   check comes before 4: an ambiguous question leaves requirements unmet by nature (E17, case c01).
4. Any unmet core requirement → `insufficient_evidence` / `unreliable_extraction`.
5. Conflicting → `conflicting_evidence`; partial → `supported_with_limitations`; else `supported`.

**Free-text answer.** The user-visible answer is rebuilt from the model's answer sentences that
pass the lexical check against the verified claims and cited passages. Section references naming a
cited passage ("21 CFR 211.208") are ignored by that check. Dropped sentences are recorded in
`answer_sentences_dropped`. Without this step the free-text field could state things no claim
establishes. Replaying recorded runs shows that 23–33% of answer sentences fail the check (some of
them are valid paraphrases the strict check rejects; see docs/CLAIM_VERIFICATION.md).

## Development data

`evals/sufficiency/cases.yaml` has 21 cases written by the coding agent, covering each failure mode:
redacted values (6), a missing core value or document (7), peripheral gaps (5), ambiguity (2) and
conflict (1). No source passage is test gold. These are development cases: the policy was built
and adjusted against them, so results on them are not independent evidence. The nine historical
test questions to decline were not used.

## Results (E17, Claude Haiku 5.5, one run per configuration, scorer v1)

| Set | v1 answerer | Sufficiency, run 1 | Run 2 | Run 3 (frozen) |
|---|---|---|---|---|
| Sufficiency cases (21) | 12/21 | 19/21 | 18/21 | **19/21** |
| redacted values | 0/6 | 6/6 | 6/6 | 6/6 |
| FDA dev (34) | 30/34 (frozen run) | — | 28/34 | **28/34** |
| Insurance dev (21) | 20/21 (frozen run) | — | 15/21 | **15/21** |
| Adversarial (18) | 15/18 (frozen run) | — | 13/18 | **15/18** |

Run 1 covered only the sufficiency cases. Between runs 2 and 3, two general changes were made, both
from dev evidence:

- Prompt: a requirement is something the documents must state, not a fact only the asker knows or
  the question's premise; a question asking whether something is allowed is answered by the rule
  that governs it.
- Sentence check: references to cited sections are ignored.

These fixed the false-premise cases (adversarial 13 → 15). They did not fix the main loss. Four
insurance dev questions (ins-020, ins-021, ins-029, ins-033) and one FDA question (fda-012) are
declined because the model itself labels them `unsupported` under the sufficiency prompt. The v1
prompt answered them correctly. The deterministic policy is not the cause: those answers have no
verified claims at all. One run per configuration can't separate this from run-to-run variation,
but the pattern is consistent across runs 2 and 3.

**Test (observed, not a new run).** The frozen policy's deterministic part, replayed over the
recorded E15 test runs: FDA 26/35 → 27/35 (fda-067, a question to decline whose value is
redacted, is now marked unreliable); insurance unchanged at 22/23. fda-067 is a near-duplicate of
dev fda-028 (docs/LEAKAGE.md), so this gain is weak evidence. The replay can't apply the model's
own requirements (the recorded runs predate them), so it says nothing about the false declines
above.

## Rejected or not done

- Converting every recorded `partial` answer into a decline: on dev, partial answers are usually
  correct, so this would have added false declines.
- Requiring every routed document: caused false declines (ins-027, adv-ins-09). Documents are now
  required only on explicit comparison wording.
- Treating "how much" as money: caused false declines (fda-017, fda-052, ins-013). Value types are
  now read from the question's form.
- Further prompt iteration on dev: stopped after run 3 to keep within the approved spend and to
  avoid fitting the prompt to 55 dev questions.

## Next

The policy is right on the cases it targets and wrong to let the model's self-assessment decline
answerable questions. Two options to test on new data: (a) use the model's `unsupported` only when
no claim verifies and retrieval scores are low, otherwise retry once with the v1 prompt; (b) keep
the v1 answer step and run sufficiency as a separate, second pass over its verified claims.
