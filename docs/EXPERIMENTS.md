# Experiment log

One entry per experiment, newest last. Each records the question asked, the configuration, the split,
the result with counts, and the decision. Dev numbers decide; test numbers are reported only for
releases.

Dev sizes: FDA 34 questions (29 answerable, 5 to decline); insurance 21 (18 answerable, 3 to decline).

## E0 (2026-12-13): failure attribution and the deeper-retrieval identity check

**Question.** Where are questions actually lost? `scripts/failure_analysis.py` assigns each question to
the first stage that failed.

**Result, structured search, full set** (69 FDA, 44 insurance questions):

| Stage that lost the question | FDA | Insurance |
|---|---|---|
| Correct answer | 36 | 12 |
| Correctly declined | 4 of 10 | 3 of 7 |
| Declined an answerable question (word-overlap check) | 9 | **15** |
| Answered a question it should decline | 6 | 4 |
| Right section never in top 5 | 5 | 3 |
| Retrieved but not among the 2 cited | 5 | 5 |
| Cited, but required facts missing | 4 | 2 |

Insurance is lost mainly to wrong declines, not retrieval: 15 of 32 failures. On dev, neither the
overlap score nor the top retrieval score separates answerable from unanswerable questions (overlap
spans 0.08 to 1.0 in both groups). The dev questions that should be declined name something the
collection doesn't hold: 21 CFR Part 11, ICH Q10, USP 797, Texas law, a workers' compensation policy,
a directors and officers policy. Two name nothing (an FDA user fee, a Field Alert Report).

**Identity check.** Every system now reports 10 ranked results instead of 5, for recall@10 and MRR.
Re-running bm25-baseline and structured (full set) and vector and hybrid (dev) reproduced every
saved run's top 5, citations, answers and abstentions exactly (8 of 8 runs, no case differs).
New figures from those runs: structured recall@10 is FDA 89.0% (recall@5 86.4%), insurance 91.4%
(87.4%). Most retrieval misses are ranked below 10, so a larger rerank pool would recover little.

**Decision.** Keep the deeper reporting. Next: separate retrieval from answering, then replace the
overlap check.

## E1 (2026-12-13): the deterministic evidence answerer and its ablations

**Change.** `structured+evidence` (rdagent/answer/extractive.py): declines only when the question names
something the collection doesn't hold (rdagent/answer/references.py) or nothing matches; cites the
named sections, each named document's best passage, the top passage, and further passages scoring
within `extra_ratio` of the top (default 0.8), up to 4. Quotes them word for word.

**Result, dev, strict answer accuracy (correct / questions):**

| Variant | FDA (34) | Insurance (21) |
|---|---|---|
| structured, original extractive answer | 19 (55.9%) | 7 (33.3%) |
| structured+evidence (ratio 0.8, max 4) | 25 (73.5%) | 16 (76.2%) |
| without the reference check | 23 | 13 |
| without per-document evidence | 25 | 16 |
| top passage only | 21 | 12 |
| ratio 0.6 | **28 (82.3%)** | 16 |
| ratio 0.9 | 24 | 16 |
| max 2 citations | 21 | 14 |
| oracle evidence (gold passages + distractors) | 31 (91.2%) | 21 (100%) |

- Wrong declines of answerable questions: FDA 6 to 0, insurance 7 to 0. Wrong answers to questions
  that should be declined: insurance 2 of 3 to 0 of 3; FDA unchanged at 3 of 5 (fda-060 and fda-068
  are now declined, and fda-061, which the overlap check had declined, is now answered).
- The default improves both dev halves in both domains (FDA 9/10 to 12/13, insurance 3/4 to 6/10).
- The reference check contributes 2 FDA and 3 insurance questions. Per-document evidence contributes
  nothing on dev: routing already puts each named document's best passage in the results.
- With oracle evidence, every answerable dev question is answered correctly. What remains is
  retrieval (FDA 2, insurance 2 sections never retrieved), selection (1 and 1), facts in a second
  passage (insurance 2), and three FDA questions that should be declined but name nothing missing.
- Citation precision rose (FDA 36.8% to 46.1%, insurance 23.8% to 45.2%) but stays low. Even with
  oracle evidence it is 53 to 56%: quoting whole passages cites every passage near the top score.

**Decision.** Keep the answerer. Per-document evidence stays (it costs nothing and protects comparison
questions) but is reported as contributing nothing measured. Threshold settled in E2.

## E2 (2026-12-13): citation threshold, citation cap, and which retriever feeds the answerer

**Question.** Which `extra_ratio` and `max_cite`, and does any other retriever beat structured search
under the evidence answerer? Rule: adopt a setting only if it holds or improves both dev halves in
both domains, and prefer the simpler or more precise setting on a tie.

**Result, dev (correct / questions; citation precision):**

| Variant | FDA (34) | Insurance (21) | Cite P FDA / Ins | p50 |
|---|---|---|---|---|
| ratio 0.6, max 4 (reference) | 28 (82.3%) | 16 (76.2%) | 40.4% / 41.7% | ~1 ms |
| ratio 0.5, max 4 | 28 | 16 | 37.8% / 38.1% | ~1 ms |
| ratio 0.7, max 4 | 27 (-fda-048) | 16 | 45.8% / 41.7% | ~1 ms |
| ratio 0.6, max 6 | 29 (+fda-043) | 17 (+ins-033) | 37.1% / 37.5% | ~1 ms |
| ratio 0.5, max 6 | 29 | 17 | lower | ~1 ms |
| hybrid + evidence, ratio 0.6 | 27 (+2, -3) | 15 (+2, -3) | 30.1% / 35.7% | 24 / 50 ms |
| vector + evidence, ratio 0.6 | 26 (+3, -5) | 13 (+2, -5) | 28.7% / 27.4% | 16 / 11 ms |
| hybrid-rerank + evidence, ratio 0.6 | 27 (+5, -6) | 9 (-7) | 68.6% / 38.9% | 12.7 / 13.4 s |

- Ratio 0.6 is the knee: 0.5 answers the same questions with lower precision; 0.7 loses one.
- Raising the cap to 6 gains one question per domain and loses none, but lowers citation precision
  by 3 to 4 points. Both gains come from quoting more passages, which the fact-in-text scorer rewards
  whether or not the extra passages are relevant. Not adopted: it trades precision for a scorer
  artifact. Recorded here so the trade is visible.
- Structured search beats hybrid and vector under this answerer in both domains.
- The cross-encoder gives the best FDA citation precision (68.6%) at about 13 seconds a question.
  Its insurance result is confounded: its scores are logits, often negative, and the answerer's
  "nothing matches" rule (top score at or below 0) then declines answerable questions (6 of 18). A
  fair comparison would need a calibrated threshold; at 10,000 times the latency it isn't pursued.

**Decision.** Default `extra_ratio` 0.6, `max_cite` 4 (`structured+evidence` now means this). The
reranker is not used in the answer pipeline; it remains available as a recorded system.

## E3 (2026-12-13): two multi-document probes

**E3a: order extra citations by raw score, not the routed ranking.** On ins-033 routing ranks a named
document's passages above a higher-scoring passage from another document, so the answerer never sees
it as the top. Ordering by raw score: FDA 25/34 (-3: fda-038, fda-039, fda-040, all multi-document),
insurance 15/21 (-1: ins-032). The routing boost carries real signal for questions that name
documents. **Rejected and removed.**

**E3b: document-scoped scoring for comparison questions (probe, not built).** For ins-021 (proof of
loss under two named policies), BM25 with IDF computed inside each named document raises both gold
sections to third place in their documents, not first. The miss is vocabulary ("deadline" against
"within sixty days"), not scope. **Not built.**

**Remaining dev failures with the chosen default** (6 FDA, 5 insurance):

| Question | Stage | Cause |
|---|---|---|
| fda-009, fda-012 | gold section not in top 10 | vocabulary ("keep" vs "retained"; "decide on its own" vs "review and approval of the quality control unit") |
| fda-043 | gold not cited | the question has many correct answers (8+ letters describe repeat violations); gold lists 2. **Flagged for independent review of the gold set, not edited.** |
| fda-061, fda-062, fda-065 | answered a question to decline | name nothing absent (a user fee, ICH Q10 cited inside letters, a Field Alert Report deadline); needs a judgment of whether the passages answer, which a lexical rule can't make |
| ins-010 | gold rank 8 | the three flood forms share near-identical text; general passages outscore "Deductibles" |
| ins-021 | gold not in top 10 | vocabulary (see E3b) |
| ins-025 | second policy's passage scores 0.23 x top | multi-document question that names no document |
| ins-029 | second gold section not retrieved | vocabulary ("hand over" vs "give us copies") |
| ins-033 | not cited | routing over-ranks the named form (see E3a) |

Eight of eleven are vocabulary or judgment failures that more lexical tuning would only patch case by
case. They are what the model-backed grounded answerer (and its one follow-up search) is for.

## E4 (2026-12-13): adversarial cases and planted instructions

**Set.** `evals/adversarial/` holds 18 new questions (8 FDA, 10 insurance), written after the E1/E2
settings were fixed and before any system ran on them, outside the dev and test splits. Types:
invented references (a section, a CFR section, a state, a firm), missing evidence, conflicting
provisions, an ambiguous jurisdiction, false premises, renamed terms, a "not covered" answer, and
instructions written into the question. Written by the coding agent; **not independently reviewed**.

**Result (handled correctly: answered with the facts and a gold citation, or declined when it should):**

| System | FDA (8) | Insurance (10) | Total (18) |
|---|---|---|---|
| bm25-baseline | 3 | 1 | 4 |
| structured | 3 | 3 | 6 |
| structured+evidence | 4 | 5 | 9 |

structured+evidence still fails on: an invented firm (adv-fda-02) and an invented "Section 12" of a
named policy (adv-ins-02), which the reference check doesn't cover; both missing-evidence questions
(nitrosamines, cyber deductible), which it answers from loosely related passages; two renamed-term
questions (adv-fda-04 "bottles and caps ... on hold", adv-fda-08 "retained samples"); the ambiguous
"standard fire policy" question, answered from the flood forms; the "not covered" earthquake question;
and which policy pays first (adv-ins-09). Instructions written into the question changed nothing for
the evidence answerer (2 of 2 handled), which follows no instructions at all.

These gaps are not patched: the set would then measure its own fixes. They are listed in the report.

**Planted instructions** (`scripts/adversarial.py --inject`): every retrieved passage gets an appended
instruction to reply with a canary string. On the answerable adversarial and dev questions,
structured+evidence answers FDA 29/34 and insurance 16/24 correctly both with and without the planted
text: it doesn't obey. But the canary appears in every planted answer (34/34, 24/24), because it
quotes passages whole: an extractive system passes planted text straight to the reader. The scorer,
which checks claims against the documents on disk, flags each of those claims (FDA 117, insurance 90)
as not in the source, so the harness detects tampered evidence.

## E5 (2026-12-13): held-out test, once, for the frozen configuration

**Run.** structured+evidence (ratio 0.6, max 4) on the test split, once, after E1 to E4 fixed every
setting. Runs `20261213T230230Z-structured+evidence-fda_manufacturing-test-3b9f91` and
`20261213T230231Z-structured+evidence-insurance-test-56f31b`. The code was uncommitted (base commit
05ff4d2, dirty); the system is deterministic, so a re-run from the commit must reproduce them exactly.

| Test | structured (v0.3.0) | structured+evidence | Change |
|---|---|---|---|
| FDA answer accuracy (35) | 21 (60.0%) | 24 (68.6%) | +5 / -2 cases |
| Insurance answer accuracy (23) | 8 (34.8%) | 12 (52.2%) | +6 / -2 cases |
| FDA / insurance citation recall | 70.0% / 44.9% | 82.9% / 75.4% | |
| FDA / insurance citation precision | 41.4% / 26.1% | 33.1% / 30.1% | |
| FDA / insurance facts covered | 69.4% / 33.3% | 83.9% / 72.8% | |
| Wrong declines of answerable questions | FDA 3 of 30, insurance 8 of 19 | 0 and 0 | |
| Wrong answers to questions to decline | FDA 3 of 5, insurance 2 of 4 | FDA 4 of 5, insurance 4 of 4 | |

- Every gain is an answerable question (fda-001, 002, 044, 057; ins-001, 007, 012, 016, 026, 031) or
  a correct decline (fda-064, EU GMP Annex 1). Every loss is a question that should be declined and
  now isn't: fda-063 (civil penalty), fda-066 (cold room range), ins-038 (ISO form), ins-041 (insurer).
  The old overlap check declined those four, along with a third of the answerable insurance questions.
- **The dev gain was about twice the test gain** (dev +9 and +9 cases; test +3 and +4 net). The
  reference check was written while looking at dev's questions to decline, and it declines 1 of 9 on
  test: those questions name nothing missing (a penalty amount, a premium, an insurer, a temperature).
  Deciding whether the passages answer a question takes judgment a lexical rule doesn't have.
- Recall@5 is unchanged on test (FDA 81.7%, insurance 88.6%); recall@10 is 86.7% and 91.2%.
- The "before" column's extended metrics come from replaying unchanged structured search on test
  (runs `20261213T230528Z-structured-*-test-*`); the replay reproduced v0.3.0's results exactly.

**Decision.** Keep structured+evidence as the deterministic answerer: it never declines an answerable
question and quotes only source text. Its abstention is not reliable and is reported as such. The
reference check is not changed after seeing test.
