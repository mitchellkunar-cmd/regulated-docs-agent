# Semantic verification, evidence sufficiency and retrieval intelligence (phase 4)

Status: **development results on the dev split and the adversarial cases only.** Nothing here was
run on the held-out test split, and nothing here is evidence of production readiness. Scorer v1 is
unchanged and is the reported score throughout.

Experiments E21–E29 in [EXPERIMENTS.md](EXPERIMENTS.md). Corrections made in phase 5 after review
(the size of E's paired gain, the caution on pooled tests, the separate live run, false answers as an
observed count, automated judgments, the scope of the retrieval finding, and the second-pass
fallback) are marked in the text and listed in [CHANGELOG.md](../CHANGELOG.md). Spend is recorded in
`.cache/spend/phase-p4.json`. That is a local, transactional estimate kept before every call,
not a limit the provider enforces.

## Architecture

The grounded answerer (`src/rdagent/answer/grounded.py`) keeps its original answering prompt and
schema (prompt hash `b3330fd2…`, unchanged since E15). Everything new runs after generation and is
off by default. The default configuration's recorded config is identical, field for field, to the
frozen E15 run.

```
question ─► retrieval (hybrid; optional planners / multi-query) ─► generation (original prompt)
   ─► verification pipeline ─► second pass (optional) ─► follow-up search (optional, once)
   ─► escalation (optional) ─► answer rebuilt from verified claims and sentences only
```

**Verification pipeline** (`src/rdagent/answer/verification.py`), `verification="semantic"`:

1. **Citations.** Passage ids must be in the evidence the model was given.
2. **Quotes.** The quote must appear word for word in a cited passage; a misattributed quote is
   repointed.
3. **Values.** Every number in the statement must be in the cited text. References to the cited
   section are ignored.
4. **Modality signals** (`modality.py`). These flag changed obligations or permissions, coverage,
   negation, and dropped exceptions. They are passed to step 5 as notes and are **never a
   rejection**.
5. **Semantic verification.** An LLM verifier with its own prompt judges each statement against its
   cited passages. It runs in one of three modes:
   - individual: one call per claim;
   - bounded-parallel: the same calls, at most 4 at a time;
   - batched: one call per answer.

   Any error fails closed.
6. **Repair** (optional). A rejected claim gets one call asking for a faithful restatement from its
   quote and passage, or none. The restatement goes through steps 1–5 once.
7. **Reconstruction.** Each sentence of the free-text answer is verified against the kept claims and
   their passages; unsupported sentences are dropped.
8. **No unsupported additions.** The answer is the kept sentences plus the verified claims.

Lexical term coverage, which used to reject paraphrases, is now only recorded
(`lexical_coverage_ok`).

**Second pass** (`second_pass.py`) is a separate post-generation judge. Given the question, the
verified statements and the documents they come from (title, jurisdiction, version), it reports
whether each of these is established:
- the central question;
- the requested values;
- the conditions and exceptions;
- the jurisdiction and version;
- any conflicts.

Requirements are labeled core or secondary, so a peripheral gap gives a limited answer, not a
decline. It reports a targeted search query, which the follow-up step uses once. Retrieval
similarity is never treated as sufficiency.

**Escalation** (`routing.py`) re-answers with a stronger model on observable triggers:
- declined;
- verification failed;
- unresolved requirement;
- conflict;
- ambiguity;
- multi-document;
- conditions;
- repeated retrieval failure.

It never escalates on the model's confidence alone.

**Budget** (`budget.py`). Each call reserves its worst-case cost before it is sent, under a file lock
shared by threads and processes. The cost is settled at actual usage afterwards. A failed or
interrupted call is charged in full. An unreadable state or a held lock fails closed. This is
local accounting of estimates, not a guarantee from the provider.

## Configurations compared (E23–E26)

| | Verification | Second pass | Repair + follow-up |
|---|---|---|---|
| A | lexical (original) | – | – |
| B | semantic, batched, signals | – | – |
| C | lexical | yes | – |
| D | semantic | yes | – |
| E | semantic | yes | yes |

B, C, D and E were first **replayed over A's recorded generations**
(`scripts/pipeline_compare.py`): the identical model output, evidence and call count. A
difference from A is therefore due only to verification and sufficiency. E was then also run live.

**Replay over A run 1 (dev 55 + adversarial 18 = 73 questions; 58 answerable, 15 to decline):**

| | Correct | Answerable correct | False answers | False declines | Fact coverage | Citation P / R | Multi-doc | $/question | p50 / p95 s | Calls/q |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 65/73 | 51/58 | 1/15 | 1 | 0.922 | 0.788 / 0.928 | 5/8 | 0.00159 | 4.6 / 13.7 | 1.10 |
| B | 58/73 | 44/58 | 1/15 | 1 | 0.848 | 0.780 / 0.888 | 3/8 | 0.00222 | 8.8 / 19.5 | 2.69 |
| C | 61/73 | 46/58 | 0/15 | 7 | 0.828 | 0.751 / 0.833 | 4/8 | 0.00193 | 7.7 / 17.4 | 1.89 |
| D | 58/73 | 43/58 | 0/15 | 6 | 0.802 | 0.748 / 0.833 | 3/8 | 0.00252 | 12.2 / 22.9 | 3.48 |
| E | 67/73 | 52/58 | 0/15 | 1 | 0.931 | 0.797 / 0.928 | 6/8 | 0.00285 | 12.2 / 26.7 | 4.27 |

Replay latency is the recorded generation time plus the replayed stages. Cost includes the recorded
generation.

**Question-level transitions against A, same generations:**

- **B:** 7 broken, 0 fixed (adv-fda-07, adv-ins-10, fda-005, fda-043, fda-052, ins-006, ins-022).
- **C:** 5 broken, 1 fixed. Broken: fda-008, fda-017, ins-010, ins-014, ins-021. Fixed: adv-ins-02,
  a false answer now declined.
- **D:** 8 broken, 1 fixed.
- **E:** 0 broken, 2 fixed (adv-ins-02, fda-039).

**E repeated: replayed over A's three independent generations, and run once live:**

| | Run 1 | Run 2 | Run 3 | Live | False answers (of 15 per run) | False declines | $/question | p50 / p95 s | Calls/q |
|---|---|---|---|---|---|---|---|---|---|
| A | 65 | 65 | 60 | – | 1, 0, 1 | 1, 1, 2 | 0.0015–0.0016 | 4.6–5.7 / 13.7–14.1 | 1.1 |
| E | 67 | 65 | 62 | 68 | 0, 0, 0, 0 | 1, 1, 4, 1 | 0.0029–0.0032 | 12.2–13.9 / 26.7–38.8 | 4.3–4.8 |

**Paired replay against A (three repeats, identical generations).** Over the three repeats E has
194 correct question-runs and A 190: **four more correct question-runs in total, or 1.33 more correct
answers per run** (of 73). E fixes 6 question-runs and breaks 2:

- fixed: adv-ins-02 twice, fda-039, adv-fda-05, ins-011, ins-017;
- broken: adv-ins-09 and ins-032, both declined in A's run 3 replay.

Exact McNemar on the 8 discordant pairs gives p = 0.29. **Read it cautiously:** the 219 pairs are 73
questions seen three times, and a question's outcomes across repeats are correlated (adv-ins-02 is
fixed twice), so the pooled test treats dependent pairs as independent and overstates the evidence.
At the question level, 5 questions are net better under E and 2 net worse; a two-sided sign test on
those 7 gives p = 0.45, and the paired difference per question is +1.8 points with a 95% bootstrap
interval of −0.9 to +4.6 (`scripts/validation_analysis.py --a "A live" --b "E replay"`, saved in
`results/bench/validation_analysis_phase4.json`). On per-question majority outcomes, E has 66
of 73 and A 64, p = 0.5. Bootstrap over questions, with each question's runs kept together:

| | Mean | 95% interval |
|---|---|---|
| A | 0.868 | 0.795–0.932 |
| E | 0.886 | 0.817–0.945 |

**The live E run is separate.** It generated its own answers, so it is not paired with any A run: its
68 of 73 is one more observation of E, not a fourth paired comparison, and the paired figures above
exclude it.

**False answers.** E answered none of the questions it should decline: 0 of 45 in the paired replays
and 0 of 15 in the live run (A: 2 of 45). **That is an observed count, not a zero rate.** The 60
observations are 15 distinct questions, each seen four times. The exact 95% upper bound on the
false-answer rate is 6.0% if the observations were independent, and 21.8% when only the 15 distinct
questions are counted; the truth lies between, and a validation set is needed to narrow it. E also
gave the most complete answers on multi-document questions (6 of 8 in two runs). The gain is not
significant on 73 development questions. It costs about 1.9× per question and about 2.5× the median
latency.

**When the sufficiency judge fails.** If the second-pass call errors or returns unreadable output,
the deterministic plan still applies and can decline. It cannot establish completeness, so since phase
5 a would-be "supported" answer becomes "supported with limitations". The answer text then says that
completeness was not checked, and the trace records `assessed: false`. Claims are verified before this
step, and a verifier error rejects the claim (it fails closed). This fallback never fired in the 316
recorded second-pass assessments, so no reported number changes
(`tests/test_second_pass_fallback.py`).

## Semantic verification (E21, E22, E24)

**Claim benchmark, re-split without leakage (E21).** The E18 split put items from 38 of 39 source
passages in both halves. The grouped split shares no passages. Its evaluation half has 147
unsupported and 54 supported claims. The ranking is unchanged:

| Verifier | Unsupported accepted | Supported rejected |
|---|---|---|
| lexical (as deployed) | 107/147 | 3/54 |
| NLI | 6/147 | 22/54 |
| LLM (Haiku 5.5) | 2/147 | 7/54 |

See [CLAIM_VERIFICATION.md](CLAIM_VERIFICATION.md) for every half's denominators.

**Modes (E22, grouped evaluation half, 201 claims in 40 groups of at most 6 from one passage):**

| Mode | Unsupported accepted | Supported rejected | Calls | Cost | Wall time per group p50 / p95 |
|---|---|---|---|---|---|
| individual (sequential) | 2/147 | 8/54 | 201 | $0.035 | 7.1 / 9.0 s |
| bounded-parallel (4) | 2/147 | 8/54 | 201 | $0.035 | 2.4 / 3.4 s |
| individual + signals | 1/147 | 9/54 | 201 | $0.036 | 2.5 / 3.7 s (parallel) |
| batched | 1/147 | 3/54 | 40 | $0.011 | 2.3 / 2.8 s |
| batched + signals | 0/147 | 5/54 | 40 | $0.012 | 2.4 / 3.0 s |

Batching was best here, but a benchmark group can hold a sentence next to its own perturbations,
which a real answer would not. That may flatter batching. The signals trade about one accepted
unsupported claim for one or two rejected supported claims, which is within noise at these counts.

**What semantic verification rejected on real answers (E24).** Over the replays of B and D, the
gate rejected 29 distinct claims at the semantic stage. Two other judges gave second opinions:

- Claude Sonnet 5.5 (`verification_audit.py`) judged 24 of the 29 supported. It is the same
  provider family as the gate, so it is not independent on its own.
- The local NLI judge, which is independent of the gate's provider, judged 26 supported.

These are **automated judgments, not verified labels.** No human has labeled these claims yet
(`results/bench/verification_audit.csv` awaits a reviewer), and "B mostly rejected supported claims"
is a working conclusion from two automated judges that agree, not an established fact.

Of the 11 rejected claims in answers B turned from correct to wrong, Sonnet judged 9 supported.
The real catches are of one kind: a claim that drops a condition the regulation attaches.

- fda-005, fda-008 and fda-040: salvage needs *both* laboratory evidence *and* premises-inspection
  evidence (21 CFR 211.208).
- fda-014: the automated-equipment alternative for yield verification.

Scorer v1 does not reward those catches. So on answers the model actually writes, the Haiku gate
mostly rejects claims that are supported, which the benchmark's 7/54 rate understated. Repair (E)
recovers them: the restated claim keeps the condition, or passes. The human-verdict column of
`results/bench/verification_audit.csv` is empty; no label was generated.

**Unsupported claims that reached answers (E29).** In the B, D and E answers, scorer v1's lexical
check flags 33 distinct claims (E: 5 to 10 of about 230 claims per run; A: 0, because that check is
A's own gate). The local NLI judge, which is independent, rates all 33 supported. Sonnet 5.5 rates 32
supported and disputes one (adv-ins-08: a California appraisal timing claim). Estimated unsupported
acceptance for E is therefore at most about 1 claim in 230 per run, pending human labels
(`results/bench/accepted_claims_audit.csv`).

## Second-pass sufficiency (E25)

C raised false declines from 1 to 7 on the same generations. In 6 of them the judge **invented a
requirement the question did not ask** and labeled it core:

- fda-008: a record-retention period;
- fda-017: what paragraph (b)(2) covers;
- ins-010: the policy edition;
- ins-014: the state-of-emergency condition;
- ins-021: extension conditions;
- ins-025: the exclusions to "accident".

So the brief's warning applies: a peripheral gap caused a blanket decline. The deterministic E17
policy had the same failure from the other side, being too eager to require values. C was not tuned
after this run. With repair and the follow-up search (E), the same judge's declines were either
resolved or matched by A's own outcome, which is why E does not show C's losses.

## Stronger-model routing (E26)

Availability was checked through the Models API, and prices on Anthropic's pricing page, on
2026-12-15, before any paid run:
- Haiku 5.5: $0.10 / $0.50 per MTok (prompts up to 100K tokens);
- Sonnet 5.5: $2 / $10;
- Opus 5.5: $4 / $20.

The triggers, computed from A's first run (`routing_triggers.py`), fire on 41 of 73 questions:

| Trigger | Questions |
|---|---|
| declined | 15 |
| retrieval failed | 15 |
| conditions | 7 |
| verification failed | 6 |
| multi-document | 3 |
| ambiguous | 2 |

They cover 6 of A's 8 wrong answers. "Declined" includes correct declines, which escalation can only
put at risk.

Claude Sonnet 5.5 answered a fixed-seed sample (seed 7) of 18 escalated and 6 non-escalated
questions under configuration A:

| Sample | Haiku 5.5 (A run 1) | Sonnet 5.5 | Cost Haiku / Sonnet |
|---|---|---|---|
| escalated (18) | 16 | 15 (fixed adv-ins-02; broke adv-fda-05, ins-033) | $0.033 / $0.361 |
| not escalated (6) | 6 | 6 | $0.011 / $0.170 |

Sonnet made no false answers. Selective escalation would have cost about 11× per escalated question
with no gain on this sample, and "strong on all" is no better on the sample. Neither is adopted.
These are single runs of 24 questions, so they cannot show a small gain either way.

## Multi-document evidence planning (P4, E27)

`src/rdagent/systems/planning.py` and `scripts/evidence_planning.py` cover no model calls. The
measurement is over 66 answerable questions from dev, adversarial and sufficiency, using the
answerer's own 8-passage evidence budget, at provision and fact level:

| Strategy | Gold passages in evidence | All gold passages | Facts in evidence | All facts | All gold documents (multi-doc 13) |
|---|---|---|---|---|---|
| global hybrid | 80/90 | 57/66 | 96/104 | 59/66 | 10/13 |
| per-document | 78/90 | 55/66 | 94/104 | 57/66 | 10/13 |
| per-requirement | 79/90 | 57/66 | 98/104 | 60/66 | 9/13 |
| per-requirement + follow-up | 79/90 | 57/66 | 98/104 | 60/66 | 9/13 |

None is adopted.
- Per-requirement gains facts on ins-020 and ins-029, but loses gold passages on ins-027 and
  adv-ins-09, and one multi-document question's second document.
- The bounded follow-up never fired: the plan's document and value requirements were always met.

Source identity, jurisdiction, version and applicability pass through unchanged. Access control
stays the store's row-level security.

**Oracle evidence (E27b, `scripts/oracle_evidence.py`).** Across A's three runs there were 27
answerable misses. In 22 of them every gold passage was already in the evidence the model saw.

The 13 questions A missed in any run were answered again with the gold passages first
(OracleRetrieval; same model and prompt; diagnosis only, since it reads the answer key; $0.03):

- **Still wrong with gold evidence (7).** These include all 6 questions A missed in every run
  (fda-033, fda-040, fda-051, ins-025, adv-ins-06, adv-ins-07), plus fda-052. Most cover one of two
  required facts. For these observed development failures, the bottleneck is answering
  (completeness), not retrieval.
- **Correct with gold evidence (6).** adv-fda-05, fda-039, fda-043, ins-011, ins-017 and ins-033.
  Five of them were missed in only 1 of 3 A runs, so run-to-run variation explains them as well as
  retrieval does.

On this development set, better retrieval or evidence planning would not fix the misses that recur;
more complete answers would. That is a finding about these 73 questions, not a claim that retrieval is
solved: 5 of the 27 answerable misses lacked a gold passage in the evidence, FDA test misses in
earlier phases were mostly retrieval misses, and a new validation set may find different failures.

## FDA retrieval (P5, E28)

`src/rdagent/systems/query_expansion.py` and `scripts/fda_retrieval.py`. Retrieval only; the
rewrites cost $0.0078. No synonym list was added.

| Strategy | FDA (36): recall@5 | FDA facts | Insurance (30): recall@5 | Insurance facts | Insurance all-facts |
|---|---|---|---|---|---|
| global hybrid | 41/45 | 57/58 | 35/45 | 39/46 | 24/30 |
| rerank every question | 42/45 | 54/58 | 31/45 | 31/46 | 17/30 |
| selective rerank (13 + 20 fired) | 42/45 | 56/58 | 34/45 | 35/46 | 21/30 |
| multi-query, guarded rewrites | 43/45 | 57/58 | 38/45 | 43/46 | 27/30 |
| multi-query, decomposition | 41/45 | 57/58 | 35/45 | 40/46 | 25/30 |
| both | 43/45 | 57/58 | 37/45 | 42/46 | 26/30 |
| deterministic clause split | 41/45 | 57/58 | 32/45 | 41/46 | 25/30 |

On these development sets FDA retrieval is near its ceiling: 57 of 58 facts are already in the
evidence. The held-out FDA failures that motivated P5 are in the test split, which was not used.
The original query is always kept. The guard discarded 50 rewrites that dropped a reference,
number, negation or name.

Cross-encoder reranking lowers fact recall in both domains and is rejected. The guarded rewrites
are the only retrieval change with a clear evidence gain (insurance facts 39→43 of 46). End to end:

| | Run 1 | Run 2 | Run 3 | Mean (of 73) | Insurance dev (of 21) | $/question |
|---|---|---|---|---|---|---|
| A | 65 | 65 | 60 | 63.3 | 20, 20, 17 | 0.00159 |
| A + guarded rewrites | 61 | 63 | 66 | 63.3 | 20, 20, 20 | 0.00158 + rewrites |

End to end the means are identical, so the evidence gain does not reach the answers on these sets.
Insurance dev is steadier with rewrites, but 3 runs cannot separate that from run-to-run variation.
Not adopted. It remains the most promising retrieval candidate for the independent validation set.

SPLADE was not tried. It needs a model download that has not been approved.

## Independent evaluation

- **Scorer v1** is unchanged. v2 is not adopted: no human calibration labels exist yet.
- **Judge interface** (`src/rdagent/evals/judges.py`). It offers deterministic, local NLI,
  Anthropic, OpenAI and human-label judges.
  - Each judge records its family, model and prompt hash.
  - `require_independent` refuses to grade when no judge is independent of the production gate.
  - The OpenAI judge refuses unless separately authorized, and no OpenAI call was made.
- **Blind human review** (`scripts/review_build.py` → `results/review/blind_review.html`). It covers
  the 43 calibration answers.
  - Rated dimensions: factual correctness, claim entailment, fact coverage, citation authority,
    abstention, material omissions, conditions and exceptions, and reviewer confidence. Every
    dimension has an "uncertain" option.
  - Scorer verdicts and system names are hidden, and items are shuffled.
  - `scripts/review_adjudicate.py` computes agreement and kappa and lists disagreements for an
    adjudicator. It unblinds only after adjudication.
- **Validation set** (`src/rdagent/evals/validation.py`). It provides intake checks against
  [VALIDATION_SPEC.md](VALIDATION_SPEC.md): authorship by people other than the agent, a different
  reviewer, outcomes, strata, size and decline share. It also provides sealing by hash, a
  question-level bootstrap, and exact McNemar. No question or label was generated.

## Rejected or not adopted

| Approach | Result | Why |
|---|---|---|
| B: semantic verification without repair | 58/73 vs 65/73 on identical generations | rejects supported claims (24 of 29 per Sonnet) |
| C: second pass without repair/follow-up | 7 false declines vs 1 | invents core requirements |
| D: B + C | 58/73 | both failures |
| Selective escalation to Sonnet 5.5 | escalated sample 15/18 vs 16/18, 11× cost | no gain |
| Cross-encoder rerank (all or selective) | insurance facts 39→31 / 35 of 46 | lowers evidence quality |
| Per-document / per-requirement planning | ±2 facts, loses multi-document evidence | no clear gain |
| NLI as a gate | rejects 22 of 54 supported (grouped split) | too strict |

## Recommended default

**Keep configuration A, the E15 grounded answerer unchanged, as the default.** Freeze configuration E
(semantic verification, batched, with signals, plus repair, the second pass and one follow-up
search) as the **candidate** for the independent validation set
([VALIDATION_SPEC.md](VALIDATION_SPEC.md)). E is the only configuration that never did worse than A
on the same generations in aggregate, and it made no observed false answers (0 of 60; not a zero
rate). But its paired development gain is four question-runs over three repeats (1.33 per run of 73),
not significant by any of the tests above, and the brief forbids picking a default from development
data alone. Nothing here supports a production-readiness claim.

Not adopted, and why, are listed above. Open items:

- human labels for the 43-row calibration sheet and the 29 rejected claims;
- the independent validation set itself;
- approval to download SPLADE.

## Spend

Phase total **$2.036** of the $5.00 authorization, in 2,581 calls with 0 refused, according to the
transactional spend file (`.cache/spend/phase-p4.json`; 0 open reservations at the end):

| Model | Spend | Calls |
|---|---|---|
| Claude Haiku 5.5 (answering, verification, second pass, repair, rewrites) | $1.338 | 2,495 |
| Claude Sonnet 5.5 (routing sample: 24 questions; audits: 29 rejected + 33 flagged claims) | $0.699 | 86 |

By the brief's allocation:

| Bucket | Ceiling | Spend |
|---|---|---|
| Semantic verification (modes, B/D/E replays, both audits) | $1.00 | about $1.1 |
| Second-pass sufficiency (C) | $1.00 | about $0.1 |
| Repeats and routing (A ×3, A + rewrites ×3, Sonnet sample) | $1.50 | about $1.2 |
| Retrieval (rewrites, oracle) | $1.00 | about $0.04 |

The buckets are approximate, because one spend file holds all of them; the file total is exact. The
verification bucket's slight overrun came from contingency, as the brief allowed. Run
summaries of replays include the recorded generation's cost, which was not spent again. There were
no OpenAI calls and no test-split runs. The spend figures are local estimates kept before each call,
not provider-enforced limits.
