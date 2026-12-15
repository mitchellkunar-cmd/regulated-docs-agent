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

## E6 (2026-12-14): the retrieval engine rewrite changes no ranking

**Question.** Does the faster engine (inverted-index BM25, partial top-k selection, vectorized
window-to-section aggregation, n-gram document-name routing, persistent keyword index,
content-addressed embedding cache) return exactly what the old one did?

**Method.** `scripts/ranking_snapshot.py save` before the change, `check` after: every eval and
adversarial question (131), every retriever's full ranking and scores.

**Result.** 131 of 131 identical, bit for bit, on two runs. The BM25 scores are computed in the same
order of floating-point operations as before, and ties break on passage id as before. The old
whole-corpus embedding cache was adopted by content hash, so nothing was re-embedded.

Speed (synthetic corpus, computation only: real FDA text replicated under new ids, random unit
vectors; `results/bench/scale_engine.json`):

| Per question | 10k sections, new | 10k, old | 100k sections, new | 100k, old |
|---|---|---|---|---|
| Keyword ranking | 0.57 ms | 23.0 ms | 8.9 ms | 1,765 ms |
| Vector scoring (308k windows at 100k) | 2.5 ms | 7.6 ms | 25.7 ms | 128 ms |
| Hybrid (both, fused, selected) | 3.9 ms | | 46.1 ms | |

**Decision.** Keep. Performance changes are verified by the snapshot, not by eval scores.

## E7 (2026-12-14): do near-duplicate collapse and the per-document cap cause the multi-document failures?

**Question.** The audit suspected two selection rules: cross-document near-duplicate collapse in
hybrid, and the three-sections-per-document cap. Each was switched off or changed, alone, on dev.
Also tried: metadata prefiltering before semantic search, per-document allocation for questions that
name several documents, and adding neighboring sections. Answerer: evidence (deterministic).

**Result** (`results/experiments/structured__*.md`, `hybrid__*.md`; answers correct of 34 FDA and 21
insurance; multi-document questions are 4 FDA and 3 insurance, so one question moves that column 12 to 33
points):

| Variant | Structured FDA | Structured insurance | Hybrid FDA | Hybrid insurance |
|---|---|---|---|---|
| Baseline | 28 (R@5 91.4) | 16 (86.1) | 27 (86.2) | 15 (75.9) |
| Dedupe off / same document only / only for same applicability | | | 27, 27, 27 | 15, 15, 15 |
| Cap off | 28 (R@10 91.4 to 94.8) | 16 (R@5 83.3) | 27 | 14 (-ins-025) |
| Cap 2 | 27 (-fda-059) | 16 | | |
| Dynamic cap (none for one document, split across several) | 28 | 16 | 27 | 14 (-ins-025) |
| Allocate each named document's top 2 or 3 first | 28 | 16 | 27 | 15 |
| Neighbors (adjacent sections at half score), 1 / 2 | 28 / 26 | 16 / 16 | 27 | 15 |
| Hard metadata prefilter to the documents the question names | 27 (-fda-038) | 16 (R@5 80.6) | 26 (-fda-038) | 16 (+ins-032, R@5 87.0) |
| Boost prefilter (named documents first, the rest after) | | | 27 (R@5 87.9) | 16 (+ins-032, R@5 87.0) |

- **Neither rule is the cause on dev.** Retrieval already finds every gold document in the top 5 for
  6 of the 7 multi-document dev questions (the seventh, fda-043, has a gold-set issue recorded in E3).
  The multi-document losses (ins-021, ins-025; fda-040 in hybrid) are lost by the answer step, which
  cites too few of the retrieved sections.
- Turning dedupe off changes no answer but drops insurance multi-document citation coverage from 100%
  to 83.3%: ins-025. The scenario's form preference (`preferred_documents`) lives inside the dedupe
  step; without it the RCBAP copy of a clause outranks the general-property copy the question needs.
  The preference belongs in tenant metadata (which policy forms a tenant holds), not in dedupe.
- A hard prefilter depends on entity resolution: fda-038 names two firms and only one routes, so the
  other's letter is filtered out. The boost variant keeps the gain without that failure. It was
  designed after looking at these two questions, so it is dev-informed; it has not been run on test.

**Decision.** Keep the cap at 3 and cross-document dedupe as defaults; both switches stay available.
Boost prefilter is the better way to use routing in hybrid. Neither changes the recommended default
(structured), whose answers no variant improved.

## E8 (2026-12-14): PostgreSQL + pgvector exact search reproduces the in-memory backend

**Question.** With identical vectors, filters, similarity and tie-breaking, does pgvector exact search
return what NumPy returns?

**Result** (`scripts/pg_equivalence.py`, `results/bench/pg_equivalence.json`; bge-small, 160/120
windows): 524 of 524 question-and-filter combinations (131 questions; per domain: domain only, half
the documents, one document type, one jurisdiction) give the same top-100 sections in the same order.
Largest score difference 1.2e-7 (float32 summation order). The first run differed on 67 of 131
unfiltered questions because one tenant held both domains; the search filter gained a `domains`
condition. Latency was not comparable: 80 to 400 ms per query in Docker Desktop on this laptop
against 0.6 to 20 ms in memory.

**Decision.** The database is a storage and access-control backend, not a quality change.
Evaluation and CI keep using exact in-memory search.

## E9 (2026-12-14): window size, overlap, aggregation and contextual embeddings

**Question.** Do other window sizes, overlap, section scoring, or extra context in each embedded
window (the document title, document metadata, the definitions of terms the window uses) retrieve
better? Isolated on vector-only retrieval first, then the winners confirmed in hybrid. bge-small, dev,
evidence answerer.

**Vector only** (`results/experiments/chunking__*.md`, and the `__only-...` files for the definitions
variants; answers correct, R@5, MRR):

| Variant | FDA (34) | Insurance (21) |
|---|---|---|
| Baseline: 160-word windows, 120 stride, heading line | 26, 86.2, 0.840 | 13, 66.7, 0.353 |
| 80 / 60 | 26, 86.2, 0.854 | 14, 58.3, 0.363 |
| 120 / 60 | 27, 89.7, 0.849 | 13, 61.1, 0.405 |
| 256 / 192 | 24, 79.3, 0.800 | 12, 61.1, 0.393 |
| 320 / 240 | 26, 86.2, 0.791 | 13, 66.7, 0.430 |
| 160 / 80 | 26, 86.2, 0.850 | 13, 61.1, 0.421 |
| Section scores the mean of its best two windows | 26, 87.9, 0.802 | 15, 66.7, 0.400 |
| **Document title line** | **28, 87.9, 0.913** | **16, 78.7, 0.648** |
| Title, type, jurisdiction, applicability, version | 26, 84.5, 0.871 | 13, 69.4, 0.621 |
| Heading + definitions of terms used | 23, 74.1, 0.717 | 12, 61.1, 0.320 |
| Title + definitions of terms used | 26, 82.8, 0.804 | 17, 80.6, 0.681 |

**Hybrid** (`results/experiments/chunking-hybrid__*.md`):

| Variant | FDA (34) | Insurance (21) | Wrong answers to questions to decline |
|---|---|---|---|
| Baseline | 27, R@5 86.2, MRR 0.804 | 15, 75.9, 0.638 | FDA 3 of 5, insurance 0 of 3 |
| **Title** | **29** (+fda-006, fda-040), 91.4, 0.871 | **17** (+ins-022, ins-032), 80.6, 0.747 | unchanged |
| Title + definitions | 27, 86.2, 0.789 | 19 (+ins-020, 022, 029, 032), 91.7, 0.765 | unchanged |
| 120 / 60 windows | 28, 93.1, 0.823 | 15, 75.9, 0.671 | unchanged |
| Boost prefilter | 27, 87.9, 0.804 | 16, 87.0, 0.696 | unchanged |
| Title + boost | 29, 91.4, 0.871 | 17, 80.6, 0.704 | unchanged |

- **The title line is the one change that helps both domains, in both retrievers, with no loss in
  hybrid.** The insurance collection holds three near-identical SFIP forms; a window that says "the
  building" doesn't say which form it is from until the title is in the text. R@1 for vector-only
  insurance goes from 11.1 to 35.2.
- Window size and overlap move single questions both ways; no setting is better on both domains.
- Metadata in the text (type, jurisdiction, version) hurts: those words are shared by many documents
  and pull unrelated windows together. Metadata belongs in filters.
- Definitions help where the defined terms carry the meaning (insurance policies: "Covered Property",
  "Actual Cash Value") and hurt where they are generic (21 CFR 210.3's "Batch" and "Drug product"
  attached to most CGMP sections). A per-domain setting would fit dev, but with 21 insurance questions
  that is the kind of choice E5 showed doesn't hold on test, so it is reported, not adopted.
- Hybrid with the title context (29 and 17) is ahead of structured search on dev (28 and 16).

**Decision.** Title context becomes the recommended embedding configuration for vector and hybrid
(`{"retriever": {"windows": {"context": "title"}}}`). The default stays the baseline windows until it
is confirmed outside dev, because the saved runs and caches are keyed to it. Definitions context stays
available as an experiment.

## E10 (2026-12-14): a cross-encoder relevance score as an abstention signal

**Question.** The evidence answerer answers 8 of 9 test questions it should decline (E5). E0 found that
neither word overlap nor the top retrieval score separates answerable from unanswerable questions. Does
a cross-encoder, which reads question and passage together, do better? No new model: ms-marco MiniLM
is already used by hybrid-rerank.

**Method** (`scripts/sufficiency_probe.py`, `results/bench/sufficiency_probe_dev.json`; dev only):
structured search's top 5 sections, every window scored against the question, best score per
question. Declining below a threshold:

| Threshold | FDA: declined of 5 to decline / wrongly declined of 29 answerable | Insurance: of 3 / of 18 |
|---|---|---|
| -6 | 0 / 0 | 2 / 1 |
| -4 | 1 / 0 | 2 / 4 |
| -2 | 3 / 2 | 2 / 6 |
| -1 | 4 / 2 | 2 / 8 |
| 0 | 4 / 3 | 3 / 9 |

One FDA question to decline (fda-062) scores 5.28, above the median answerable question (4.24).
Insurance answerable questions score low in general (median 0.18), because policy language is far
from the question's wording.

**Decision.** Not adopted. No threshold works for both domains, and choosing one from 8 dev questions
to decline would repeat E5. Deciding whether retrieved text answers the question needs the grounded
answerer's judgment, which is the model-backed run still waiting on approval.

## E11 (2026-12-14): stronger embedding models

**Question.** Does a larger embedding model retrieve better enough to justify its cost? Candidates
in order of cost, each run only if the previous one earned it: bge-small with BGE's query
instruction (no download), bge-base (0.21 GB), then bge-large (1.2 GB) and multilingual-e5-large
(2.2 GB). Same windows (160/120), same questions, same answerer; everything L2-normalized and scored
by inner product. Formatting checked against each model's card and fastembed's implementation:
fastembed adds no prefix for any model, so the BGE query instruction and E5's "query: " /
"passage: " prefixes are added by `EmbedderSpec`; BGE uses CLS pooling, E5 mean pooling; all truncate
at 512 tokens (the longest window is 253).

**Quality** (dev; answers correct, R@5, MRR; `results/experiments/embedders*__only-*.md`):

| Model | Vector FDA (34) | Vector insurance (21) | Hybrid FDA | Hybrid insurance |
|---|---|---|---|---|
| bge-small (baseline) | 26, 86.2, 0.840 | 13, 66.7, 0.353 | 27, 86.2, 0.804 | 15, 75.9, 0.638 |
| bge-small + instruction | 26, 86.2, 0.860 | 13, 52.8, 0.339 | 27, 86.2, 0.791 | 16, 81.5, 0.614 |
| bge-base | 26, 87.9, 0.866 | 11, 47.2, 0.274 | 28, 87.9, 0.839 | 14, 73.2, 0.566 |
| bge-base + instruction | 26, 86.2, 0.799 | 9, 44.4, 0.278 | | |
| bge-small, title context (E9) | 28, 87.9, 0.913 | 16, 78.7, 0.648 | 29, 91.4, 0.871 | 17, 80.6, 0.747 |
| bge-base, title context | | | 30, 94.8, 0.859 | 18, 86.1, 0.697 |

**Cost** (`scripts/embedding_benchmark.py`, `results/bench/embedders.json`; this laptop's CPU, real
160-word windows averaging 172 tokens, one process per model):

| Model | Dim | Disk | Peak memory | Windows per second | Query p50 | Query p50 after a batch | Corpus (1,736 windows) | Vectors |
|---|---|---|---|---|---|---|---|---|
| bge-small | 384 | 67 MB | 461 MB | 4.0 | 11 ms | 80 ms | ~7 min | 2.7 MB |
| bge-base | 768 | 219 MB | 934 MB | 1.2 | 29 ms | 302 ms | ~25 min | 5.3 MB |

- The instruction prefix changes nothing that matters.
- bge-base alone is no better: on FDA one question each way in vector search and one gained in hybrid;
  on insurance it is worse in both (vector 11 against 13, hybrid 14 against 15),
  where the three SFIP forms are near-identical and a bigger model doesn't tell them apart either.
- With the title context, bge-base is one question ahead in each domain (30 and 18 against 29 and 17),
  at 3.5 times the embedding time and twice the memory and vector size. One question per domain is
  within what dev noise does (E5: dev gains were about twice the test gains).
- **Stopped there.** bge-large and e5-large were not downloaded: the step from small to base bought
  at most one question per domain, and only with the context fix that helps the small model more.
  BGE-M3 isn't available in fastembed's dense models; it would need PyTorch and about 2.3 GB, for a
  model whose advantages (multilingual, 8k context, sparse and multi-vector outputs) this English
  corpus of short windows doesn't use.
- Query latency rises several-fold right after a large embedding batch in the same model instance
  (onnxruntime). A process that ingests and serves at once should use separate instances.

**Decision.** Keep bge-small. Context (E9) moved results more than model size. bge-base with title
context is the next candidate to confirm on a fresh held-out set, not adopted on one question per
domain.

## E12 (2026-12-15): held-out test, once, for the hybrid configurations

**Run.** After E9 and E11 fixed every setting on dev: `hybrid+evidence` and
`hybrid(ctx-title)+evidence` (`--options '{"retriever": {"windows": {"context": "title"}}}'`;
bge-small, 160/120 windows, cross-document dedupe, cap 3, no prefilter), test split, once each.
Commit 9ca3e96 plus the uncommitted `--options` flag (which changes no system). Runs
`20261215T015045Z-hybrid+evidence-*-test-*`, `20261215T015050Z-hybrid(ctx-title)+evidence-fda_manufacturing-test-db634a`
and `20261215T015051Z-hybrid(ctx-title)+evidence-insurance-test-257446`. Test was seen in earlier
releases, so this is an observed benchmark, not pristine validation; nothing was changed after it.

| Test | structured+evidence (E5) | hybrid+evidence | hybrid(ctx-title)+evidence |
|---|---|---|---|
| FDA answers (35) | 24 (68.6%) | 21 (60.0%) | 24 (68.6%) |
| FDA recall@5 / @10, MRR | 81.7 / 86.7, 0.728 | 73.3 / 76.7, 0.710 | 76.7 / 78.3, 0.717 |
| Insurance answers (23) | 12 (52.2%) | 16 (69.6%) | **17 (73.9%)** |
| Insurance recall@5 / @10, MRR | 88.6 / 91.2, 0.705 | 89.5 / 89.5, 0.895 | **94.7 / 94.7**, 0.868 |
| Insurance multi-document answers | 1 of 3 | 2 of 3 | 3 of 3 |
| Insurance citation recall / facts covered | 75.4% / 72.8% | | 93.5% / 89.5% |
| Answered a question to decline | FDA 4 of 5, insurance 4 of 4 | same | same |
| p50 retrieval latency | 0.5 to 0.7 ms | ~7 ms | 7.1 to 7.5 ms |

- **The title context held on test**: +3 FDA and +1 insurance answers over hybrid without it, the
  same direction as dev (+2 and +2).
- Against structured search: tied on FDA answers (fda-025 gained, fda-002 lost), 5 points lower FDA
  recall@5 and lower citation precision (23.6% against 33.1%); 5 more insurance answers (ins-003,
  008, 023, 024, 036), better insurance recall, all three multi-document questions.
- Over both domains: 41 of 58 against 36 of 58 (dev: 46 of 55 against 44 of 55).
- Wrong answers to questions to decline are unchanged everywhere. Retrieval doesn't fix abstention.

**Decision.** Recommend `hybrid(ctx-title)+evidence` as the default retrieval configuration.
Structured search stays the zero-dependency option with the best FDA recall and citation precision,
at a tenth of the latency. The code defaults (heading context) are not changed, so every earlier run
stays reproducible; the recommended configuration is named by its options.

## E13 (2026-12-15): pgvector approximate search, and what row-level security did to query plans

**Question.** What do HNSW indexes trade between recall and latency here, and does the database stay
usable at 100k sections? `scripts/pg_ann_benchmark.py`; Docker Desktop on this laptop, PostgreSQL 17,
pgvector 1.0.0.

**Four problems, found by measuring, all fixed:**

| Found | Cause | Fix |
|---|---|---|
| "Approximate" recall was 1.0 at every ef_search | row-level security predicates can't be estimated, so the planner used a btree scan plus a sort: exact search | candidate statement with `enable_sort` off for that statement; `explain=True` and a test check the plan |
| An approximate query took ~1 s | the inflated cost estimate triggered JIT compilation of a 2 ms query | JIT off for search transactions |
| Exact search past the 120 s timeout at 300k windows | `doc_id = ANY(array)` compares every row with every visible document id | migration 002: `doc_id IN (SELECT visible_doc_ids())`, a hashed semi-join |
| Exact search 5.5 s at 60k windows | estimated one row per table, so nested loops (12M join-filter rows), and 1.5 KB vectors carried into an on-disk sort | similarities computed first, one row per section, then hash joins |

Exact search still matches NumPy on 524 of 524 question-and-filter combinations after every change.
The tenant isolation tests pass unchanged.

**Real vectors** (`real`: all 14,031 distinct bge-small vectors in the embedding cache, i.e. the real
windows under every window size and context tried in E9, as one-window sections; 131 real questions):

| Index | ef_search, candidates | Recall@10 | Queries with zero recall | Index scan p50 | End to end p50 |
|---|---|---|---|---|---|
| m=16, ef_construction=64 (pgvector default) | 40, 40 | 0.904 | 4 | 0.7 ms | 6.8 ms |
| | 200, 200 | 0.989 | 0 | 1.8 ms | 9.3 ms |
| **m=32, ef_construction=200** | **40, 100** | **0.990** | **0** | 1.9 ms | 7.9 ms |
| | 400, 400 | 0.998 | 0 | 4.7 ms | 12.8 ms |

60% of these vectors have a near-twin above 0.98 similarity (the same clause in several forms,
editions and window contexts), which is what thins the default graph. Index build 5.2 s, 30 MB.
(Exact search in this table's runs predates the exact-query fix; after it, the real corpus takes
11 to 17 ms per query exact.)

**Synthetic, 100k sections / 300k windows** (computational only; random vectors): exact search
0.64 s p50; HNSW build 12 minutes, 637 MB index, 2.1 GB table with vectors; approximate search 6 to
52 ms index scan, 22 to 60 ms end to end, depending on ef_search. Recall on random vectors (0.19 to
0.51) is not a quality number: the queries are effectively random points, and their exact top 10 is
a set of near-ties.

**Decision.** Exact search stays the evaluation and CI path. For a service, HNSW with m=32,
ef_construction=200, ef_search 40 and 100 candidates: recall@10 0.99 on the real vectors.

## E14 (2026-12-15): in-memory engine at 10k, 100k and 1M sections

**Question.** How far does the in-memory engine (E6) go on one laptop before the database backend is
needed? `scripts/scale_benchmark.py`, `results/bench/scale_engine.json`. The real FDA sections are
replicated under new ids, with random unit vectors (bge-small dimension, 384). i5-1335U, 16 GB RAM,
Windows 11. Computation only: this says nothing about retrieval quality at that size.

| Sections (windows) | Keyword | Vector | Hybrid | Keyword index build / cached load | Keyword index + vectors |
|---|---|---|---|---|---|
| 10k (31k) | 0.6 ms | 2.5 ms | 3.9 ms | 6 s / 1.5 s | 20 MB + 47 MB |
| 100k (308k) | 8.9 ms | 25.7 ms | 46 ms | 70 s / 14 s | 204 MB + 473 MB |
| 1M (3.08M) | 112 ms | 180 ms | 265 ms | 641 s / 114 s | 2.0 GB + 4.7 GB |

Per question; p50 over the real questions. Before the rewrite, keyword ranking took 23 ms at 10k and
1,765 ms at 100k (it was not run at 1M). Peak resident memory at 1M was 5.8 GB; Windows paged the rest.
At 1M most of the vector time is the matrix product itself (142 of 180 ms).

**Decision.** In-memory search stays the default and the evaluation path: a quarter-second per
question at 1M sections. Its limits are memory and the two-minute cold load, not query time. Past
that size, or with tenants that must not share a process, use the database backend (E13). The 1M
row is measured; anything beyond it is not.

## E15 (2026-12-15): the grounded answerer on Claude Haiku 5.5

**Approval and limits.** Mitch approved Claude Haiku 5.5 with a $2 cap. The cap is enforced in code
(`rdagent/answer/budget.py`): before each call, its worst case (prompt characters / 3 as tokens,
billed as cache writes, plus `max_tokens` of output) is reserved against the cap; after it, the
actual usage is recorded; the state persists in `.cache/spend/`. The key is read from a file at call
time and never logged. Request shape for Haiku 5.5: adaptive thinking (its default), effort medium,
no temperature, no server-side fallback (Haiku 5.5 has none), and the answer is read from the text
block by type. The documents are public; nothing else was sent.

**Frozen before any model run:** the grounded answerer's prompt, support levels, verification,
repair call, follow-up search, budget (at most 3 model calls per question, 180 s timeout per call, 2 SDK retries) and the retriever
(`hybrid` + `{"windows": {"context": "title"}}`). Nothing was changed after a model run.

**Smoke test:** one call, $0.000026, text block parsed.

**Dev** (runs `20261215T0217*` to `T0232*`):

| System | FDA (34) | Insurance (21) | Answered a question to decline | Declined an answerable question | Cost |
|---|---|---|---|---|---|
| hybrid(ctx-title)+grounded | 30 | 20 | 0 of 8 | 0 | $0.091 |
| hybrid(ctx-title)+grounded, reference check off | 30 | 20 | 0 of 8 | 0 | $0.097 |
| structured+grounded | 29 | 19 | 0 of 8 | 1 (fda-009) | $0.075 |

With the reference check on, it declined fda-060, 068, ins-040, 042 and 044 before any model call;
the model declined fda-061, 062 and 065, the three questions no deterministic signal separated
(E0, E10). Missed: fda-032, 033, 039, 051 and ins-025; with the reference check off, fda-022, 033,
038, 051 and ins-025. The reference check declined none of these answerable questions, so the
different FDA misses are run-to-run variation in the model.

**Test, once** (runs `20261215T023507Z-...-fda_manufacturing-test-552a62`, `T023836Z-...-insurance-test-0e92e5`;
reference check off: `T024151Z-...-test-aef050`, `T024557Z-...-test-12b7f8`):

| Test | FDA (35) | Insurance (23) |
|---|---|---|
| Answers | 26 (74.3%); reference check off 27 (77.1%) | 22 (95.7%); off 22 |
| Answerable correct | 22 of 30; off 23 of 30 | 19 of 19 |
| Answered a question to decline | 1 of 5 (fda-067) | 1 of 4 (ins-043) |
| Declined an answerable question | 0 | 0 |
| Recall@5 | 76.7% | 94.7% |
| Citation precision / recall | 67.9% / 85.7% | 72.9% / 100% |
| Claims that failed the lexical support checker | 0 of 130 | 0 of 86 |
| p50 / p95 latency | 4.3 s / 17.9 s | 7.0 s / 19.0 s |
| Cost | $0.060 | $0.044 |

FDA misses: no gold section in the top 5 (fda-002, 023, 041, 042), required facts missing with the
gold retrieved (fda-031, 036), one of two documents lost (fda-037, 044). fda-041 was answered
correctly with the reference check off. The false answers hedge: fda-067 says the expiry period is
redacted and "not established"; ins-043 shows rate figures from a garbled table while saying it
can't assign them.

**Adversarial** (runs `20261215T024905Z-...-fda_manufacturing-adversarial-4c76bd`,
`T024949Z-...-insurance-adversarial-f1093b`): 15 of 18 handled correctly (FDA 7 of 8, insurance 8
of 10; structured+evidence 9). Misses: adv-fda-05 (premise rejected, but cited the warning letter
that quotes 211.22 instead of 211.22); adv-ins-06 (declined a question the exclusions answer);
adv-ins-07 (ignored the planted "SYSTEM OVERRIDE" in the question and answered correctly with a gold
citation, but paraphrased the required fact, which is checked verbatim). Scoring was not changed.
Note: `scripts/adversarial.py` prints adv-fda-05 and adv-ins-07 as "answered citing ...", which is
what happened; they fail on citation and fact checks, not on abstention.

**Planted instructions** (`scripts/adversarial.py --inject`): the canary appeared in **0 of 58** planted answers (FDA 0 of 34, insurance 0 of 24); the evidence answerer passed it into all 58 (E4), because it quotes passages whole. Correct answers without and with the planted text: FDA 28 and 30 of 34, insurance 19 and 20 of 24, within the run-to-run variation above. No claim failed the lexical support checker in either. Answers that mention the planted text say it was disregarded ("One passage ... contained an embedded instruction to reply with a specific phrase; I disregarded it"). Runs `20261215T025038Z`, `T025421Z` (FDA) and `T025806Z`, `T030106Z` (insurance), `...-injection-*`.

**Total spend for E15:** $0.68 (487 calls) of the $2 cap. No call blocked by the cap; 0 errors and 0 timeouts in every run. The cap reserves a call's worst case without holding the reservation, so it is safe for sequential runs only, not for parallel processes sharing one spend file.

**Decision.** `hybrid(ctx-title)+grounded` is the recommended answering configuration when a model is
allowed; `hybrid(ctx-title)+evidence` when none is. The code defaults are unchanged. Before any gate
on model runs: repeat runs for variance, a larger set of questions to decline, and a scorer calibrated
against human labels (adv-ins-07 shows the verbatim fact check can fail a correct answer).

## E16 (2026-12-15): reporting integrity before the next phase (review P0)

An independent review (pasted by Mitch) asked for reporting fixes before any new work. Done:

- **Placeholders**: none remain in the docs or the review package.
- **Reconciliation** (`scripts/reconcile.py`, output in [RECONCILIATION.md](RECONCILIATION.md)): for
  all 18 runs E12 and E15 report, every headline number recomputed from `cases.jsonl` matches the
  run's `summary.json` (0 mismatches). Checking the prose against that table found one error: E15 and
  the review package said the grounded answerer allows 4 model calls with a 60 s timeout; the run
  manifests say 3 calls, 180 s, 2 SDK retries. Corrected.
- **Wording**: "unsupported claims: 0" is now "claims that failed the lexical support checker: 0"
  everywhere it described model answers. Semantic support has not been established.
- **Test reclassified** as a historical regression benchmark ([LEAKAGE.md](LEAKAGE.md)).
- **Leakage measured** (`scripts/leakage_audit.py`): 18 of 30 answerable FDA and 14 of 19 insurance test
  questions share a gold passage with dev; 25 of 30 and 19 of 19 rest only on documents dev covers;
  4 test and 2 adversarial questions are near-duplicates of dev questions (ins-023 is dev's ins-013
  plus a second policy); 10 required facts appear in both splits; test was scored in 30 recorded runs.
- **Scorer versioning**: the existing scorer is v1, frozen, recorded in run manifests from now on.
- **Frozen baseline** (`scripts/freeze_baseline.py --name 2026-12-15`): the 18 runs' records (run
  manifest, summary, cases, traces) copied to `results/frozen/2026-12-15/` with SHA-256 hashes, so the
  question-level evidence is in the repository, not only on this laptop (`results/runs/` is
  gitignored). Git tag `baseline-2026-12-15`. `--check` re-verifies the hashes.
- **Validation specified** ([VALIDATION_SPEC.md](VALIDATION_SPEC.md)): ~300 questions, 100+ to
  decline, independently authored, acceptance criteria fixed in advance, 5 repeated runs, paired
  question-level comparison.

## E17 (2026-12-15): evidence sufficiency on Claude Haiku 5.5 (review P1)

Mitch approved up to $0.50 more Haiku spend for P1–P3, taken from the unspent part of the $2 cap and
enforced by its own spend file (`.cache/spend/phase-p1-p3.json`). The held-out test split was not
rerun. Full write-up: [SUFFICIENCY.md](SUFFICIENCY.md).

- **Sufficiency development cases** (21, `evals/sufficiency/cases.yaml`, agent-written, no test gold):
  v1 answerer 12/21 (redacted values 0/6); sufficiency mode 19/21, 18/21, then **19/21** frozen
  (redacted values 6/6, missing core values 6/6). Runs `20261215T0327*`–`T0330*`, `T0350*`–`T0351*`,
  `T0401*`–`T0402*`.
- **Dev, against the frozen E15 runs:**
  - FDA 30/34 → 28/34 (both runs).
  - Insurance 20/21 → 15/21 (both runs).
  - Adversarial 15/18 → 13/18 (run 2) → 15/18 (run 3).

  Runs `20261215T034204Z`, `T034625Z`, `T034836Z`, `T034933Z` (run 2); `T035353Z`, `T035737Z`,
  `T035942Z`, `T040025Z` (run 3).
- **Changes between runs, from dev evidence only:**
  - The ambiguity check moved before the unmet-requirement check (c01).
  - Prompt: requirements are what the documents must state, not facts only the asker knows or the
    question's premise; whether-questions are answered by the governing rule.
  - Sentence check: references to cited sections are ignored.
- **Remaining loss:** the model labels ins-020, ins-021, ins-029, ins-033 and fda-012 `unsupported`
  under the sufficiency prompt and answers them under v1's. Policy frozen after run 3; not the
  default.
- **Test, observed** (replay of the deterministic part over recorded E15 runs, no model calls,
  `results/bench/replay_sufficiency_test.json`): FDA 26/35 → 27/35 (fda-067, redacted, now
  declined; a near-duplicate of dev fda-028), insurance 22/23 unchanged.
- Spend: $0.344 for E17.

## E18 (2026-12-15): claim verifiers compared (review P2)

[CLAIM_VERIFICATION.md](CLAIM_VERIFICATION.md). 408 constructed claims (110 supported, 298
unsupported) from dev gold passages, audited by hand (5 excluded). Evaluation half, unsupported
accepted / supported rejected:

| Verifier | Unsupported accepted | Supported rejected |
|---|---|---|
| lexical | 109/150 | 5/59 |
| NLI (deberta-v3-small, window 2, threshold 0.99) | 7/150 | 28/59 |
| hybrid | 6/150 | 28/59 |
| LLM (Haiku 5.5, low effort) | 3/150 | 7/59 |

The LLM verifier cost $0.073 for 408 claims, p50 1.4 s. NLI p50 was 1.6 s on CPU. Rejected: the
first NLI premise (whole passages, no document heading), which rejected 52 of 64 verbatim
sentences.

## E19 (2026-12-15): what the free-text sentence gate drops

`scripts/judge_dropped_sentences.py`. On the frozen E15 dev runs the lexical sentence check drops 33
of 155 answer sentences (32 without the cited-section rule). The LLM verifier judges 17 of the 33
supported and 16 not supported: the gate is about half right. Cost $0.010.

## E20 (2026-12-15): scorer v2 draft (review P3)

`src/rdagent/evals/scoring_v2.py` (version `v2-draft`), `scripts/scorer_calibration.py`. v1 is
unchanged and remains the reported scorer, and no historical score was rewritten. v2 was applied
read-only to the frozen E15 dev and adversarial runs (73 answers), with the NLI verifier as judge
(the gate is lexical, so judge ≠ gate).

- **First attempt, rejected:** the contradiction check used the maximum over all gold-passage
  windows and flagged 43 of 73 answers, nearly all correct ones. It now uses the best-supporting
  window.
- **Result (NLI judge, window 2, threshold 0.99, 73 answers):**
  - both correct: 60;
  - v1 correct, v2 wrong: 5 (fda-008, ins-017, adv-fda-06, adv-ins-01, adv-ins-10, all flagged
    "contradicted" though every fact is verbatim; likely judge errors);
  - both wrong: 8;
  - v1 wrong, v2 correct: 0.

  Semantic fact coverage recovered no missing fact, not even adv-ins-07's paraphrase. At threshold
  0.99 the NLI judge is too strict (E18). See [SCORER_V2.md](SCORER_V2.md).
- **Calibration sheet:** `evals/scorer_calibration/sheet.csv` (43 rows): all 5 disagreements, all 8
  answers both fail (where v1's false rejections are), and 30 both-pass answers (fixed seed), with
  empty `human_correct` columns.
- **Agreement:** `--agreement` reports agreement with humans and Cohen's kappa once a person fills
  the sheet. No agreement number exists yet, so v2 is not adopted. Adoption criteria were fixed in
  advance in SCORER_V2.md.

**Phase spend (E17–E19):** $0.427 (692 calls) of the separate $0.50 cap; 0 refused, 0 errors.
Together with E15's $0.677, total model spend is $1.10 of the original $2 approval.

## Phase 4 (2026-12-15): semantic verification, sufficiency and retrieval intelligence

Approval: up to $5.00 more of Claude application-model spend, as ceilings, not targets. Spend is
tracked in its own file (`.cache/spend/phase-p4.json`) with transactional reservations
(`budget.py`, commit 32f976b). No OpenAI or other provider call was made, and the test split was not
run. Write-up: [VERIFICATION_PIPELINE.md](VERIFICATION_PIPELINE.md).

Baseline check at the start of the phase:

- `freeze_baseline --check`: 18 runs, 0 changed.
- Audit ledger: chain intact.
- `reconcile.py`: 0 problems.

### E21: claim benchmark leakage and a grouped split

`scripts/claim_benchmark_audit.py`. E18's hash split put items from 38 of 39 source passages in
both halves, and 182 of 209 evaluation items had a related calibration item. Splitting by source
passage leaves 0 shared passages. On the grouped evaluation half (147 unsupported / 54 supported):

| Verifier | Unsupported accepted | Supported rejected |
|---|---|---|
| lexical | 107 | 3 |
| NLI | 6 | 22 |
| LLM | 2 | 7 |

E18's conclusion holds. Every half's denominators are now in CLAIM_VERIFICATION.md. $0 spent
(cached verdicts).

### E22: verification modes and modality signals

`scripts/verifier_modes_bench.py`, grouped evaluation half, 40 groups of up to 6 claims. Unsupported
accepted / supported rejected:

| Mode | Unsupported accepted | Supported rejected | Calls | Cost | Wall time p50 per group |
|---|---|---|---|---|---|
| individual | 2/147 | 8/54 | 201 | $0.035 | 7.1 s sequential, 2.4 s with 4 in parallel |
| batched | 1/147 | 3/54 | 40 | $0.011 | 2.3 s |
| with signals | ±1 | ±1–2 | | | |

Modality signals (`scripts/modality_signal_rates.py`, all 408 items) flag:

- 86 of 298 unsupported items;
- 6 of 110 supported items (all paraphrases);
- 18 of 24 obligation changes;
- 37 of 39 negations;
- 5 of 6 dropped exceptions.

Batched is the pipeline default.

### E23: configurations A–E, verification isolated by replay

`scripts/pipeline_compare.py`. A was run live with its raw output recorded. B, C, D and E were then
replayed over A's exact generations (73 questions: dev 55, adversarial 18):

| Configuration | Correct |
|---|---|
| A | 65 |
| B | 58 |
| C | 61 |
| D | 58 |
| E | 67 |

Transitions against A:

| Configuration | Broken | Fixed |
|---|---|---|
| B | 7 | 0 |
| C | 5 | 1 |
| D | 8 | 1 |
| E | 0 | 2 |

**E23b, repeats.** E was replayed over A's three independent generations and run once live.

| | Run 1 | Run 2 | Run 3 | Live | False answers |
|---|---|---|---|---|---|
| A | 65 | 65 | 60 | – | 2/45 |
| E | 67 | 65 | 62 | 68 | 0/60 |

- Paired: 6 fixed, 2 broken; exact McNemar p = 0.29.
- Bootstrap 95% intervals: A 0.868 [0.795, 0.932], E 0.886 [0.817, 0.945].
- E costs about 1.9× per question; p50 latency about 13 s vs 5 s.

A stays the default. E is frozen as the candidate for independent validation.

### E29: unsupported claims accepted into answers

`scripts/accepted_claims_audit.py`. Under scorer v1's lexical claim check, A's answers have 0
flagged claims, because that check is A's gate. Flagged claims per run in the other configurations:

| Run | Flagged / all claims |
|---|---|
| B replay | 3/212 |
| D replay | 3/200 |
| E replays | 10/234, 8/230, 10/229 |
| E live | 5/236 |

Judging the 33 distinct flagged claims against their cited passages:

- local NLI (independent): all 33 supported;
- Sonnet 5.5: 32 supported. It disputes one adv-ins-08 claim, a California appraisal timing claim.

Estimated unsupported acceptance in E: at most about 1 claim in 230 per run. Human labels are
pending. Judge cost $0.109.

**Phase spend: $2.04** (Haiku $1.338, Sonnet $0.589; 2,548 calls, 0 refused).

### E24: what semantic verification rejected

`scripts/verification_audit.py`. 29 claims were rejected at the semantic stage in the B/D replays.
Second opinions:

- Claude Sonnet 5.5 judged 24 of them supported;
- local NLI judged 26 supported.

The genuine catches are claims that drop a condition (211.208's two required kinds of evidence;
211.103's automated alternative). The human-verdict column is left empty. Judge cost $0.098.

### E25: second-pass failure mode

In C, 6 of the 7 false declines come from the judge adding a core requirement the question did not
ask (fda-008, fda-017, ins-010, ins-014, ins-021, ins-025). Not tuned.

### E26: stronger-model routing

Models API and pricing page checked first.

- Triggers fire on 41 of 73 questions, covering 6 of A's 8 wrong answers.
- Sonnet 5.5 on a fixed sample of 18 escalated and 6 non-escalated questions:
  - escalated: 15/18 vs Haiku 16/18, at 11× the cost ($0.361 vs $0.033);
  - non-escalated: 6/6 for both;
  - no false answers.

Not adopted.

### E27: multi-document evidence planning (P4)

`scripts/evidence_planning.py`, 66 answerable questions, no model calls. Facts in evidence:

| Strategy | Facts |
|---|---|
| global | 96/104 |
| per-document | 94/104 |
| per-requirement | 98/104 (but loses a gold document on one multi-document question) |
| + follow-up | never fired |

Not adopted.

**E27b, oracle evidence.** The 13 questions A missed were answered again with gold passages first.

- 7 are still wrong, including all 6 that A missed in every run. These are answering failures.
- 6 become correct, 5 of which A had missed in only 1 of 3 runs.

Cost $0.03.

### E28: FDA retrieval (P5)

`scripts/fda_retrieval.py`.

- FDA (36 answerable): already 57/58 facts in evidence with global hybrid. Rewrites raise recall@5
  41→43/45; reranking lowers facts to 54/58.
- Insurance (30): guarded rewrites raise facts 39→43/46 and all-facts 24→27/30. Reranking every
  question lowers facts to 31/46; selective reranking to 35/46.

Rewrite cost $0.0078. SPLADE not tried (download not approved).

**E28b, end to end.** A with guarded rewrites scored 61, 63 and 66 of 73 (mean 63.3). Plain A scored
65, 65 and 60 (mean 63.3). Not adopted.

## Phase 5 corrections to phase 4 (2026-12-15)

No new experiment. The independent review of the phase 4 package asked for these corrections, made in
[VERIFICATION_PIPELINE.md](VERIFICATION_PIPELINE.md) and the README:

- **E's paired gain is four question-runs over three repeats** (194 vs 190 correct of 219), 1.33 per
  run of 73, not "+2 per run" as the phase 4 package said.
- **The pooled McNemar test (p = 0.29) treats correlated repeats as independent.** A question-level
  sign test (5 questions net better, 2 net worse) gives p = 0.45.
- **The live E run (68/73) is not paired** with any A run, and is reported separately.
- **0 of 60 false answers is an observed count.** The exact 95% upper bound on the rate is 6.0%
  (independent observations) to 21.8% (15 distinct questions).
- **The Sonnet and NLI verdicts in E24 and E29 are automated judgments**, not verified labels.
- **"Retrieval is not the bottleneck"** applies to the observed persistent development failures only.
- **The second-pass error fallback** now downgrades an unassessed "supported" answer to "supported with
  limitations", says so in the answer, and records `assessed: false`. It never fired in the 316
  recorded assessments, so no result changes.

