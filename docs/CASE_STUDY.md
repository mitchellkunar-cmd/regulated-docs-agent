# Case study: building a source-cited answer system for regulated documents

For AI engineers, technical hiring managers, deployment strategists and enterprise architects. It describes a research prototype: every number comes from development data or a held-out split that has been observed across releases, and none is an independent estimate. Details and run records: [RESULTS.md](RESULTS.md), [EXPERIMENTS.md](EXPERIMENTS.md).

## 1. Business problem

Regulated organizations answer questions from dense, versioned documents where a wrong answer has consequences. In this project's scenario, a pharmaceutical manufacturer has two such needs:

- **Quality:** what 21 CFR Parts 210 and 211 require, and what FDA has cited other manufacturers for in its warning letters, ahead of an inspection.
- **Risk:** after a flood, fire or refrigeration failure at the plant, what the flood, fire and package policies cover, exclude and require.

The requirements that shape everything else:

- **Every claim cites the exact section,** so a reviewer can check it in seconds.
- **"The documents don't say" is a correct answer.** Answering a question the documents don't support is worse than declining it.
- **Every result is reproducible and auditable,** because a reviewer, auditor or regulator may ask how an answer was produced.

## 2. Initial architecture

Versions 0.1 to 0.3 compared five retrieval systems on a labeled eval set built before any system:

- a BM25 keyword baseline;
- structured search over the document hierarchy;
- vector search with local embeddings;
- hybrid fusion of structured and vector;
- hybrid with a cross-encoder reranker.

There was no generation step. An "answer" quoted the top passages, and a word-overlap rule decided when to decline.

## 3. Evaluation methodology

**The eval set came first:**

- 113 questions across both collections (single-document, multi-document, cross-reference, table and unanswerable), each with gold passages and required facts;
- 18 adversarial cases (invented references, false premises, planted instructions).

**Integrity controls:**

- **Answer keys tied to the source.** Every required fact appears verbatim in a gold passage, and gold passages are pinned by hash; CI fails on drift.
- **Separate splits.** A fixed hash split into *dev* (tuning) and *test* (held out). Test runs are recorded in a hash-chained audit ledger.
- **Strict scoring.** A correct answer must state every required fact and cite a correct passage. Declining is scored, and false answers and false declines are reported with their counts.
- **Frozen evidence.** The run records behind every reported number are archived with hash manifests and checked in CI. The default and experimental configurations are frozen with the hashes of their prompts, options and retriever.
- **Paired statistics.** When comparing configurations, the same generations are replayed through each pipeline. The analysis is question-clustered: a bootstrap over questions, a question-level sign test and exact intervals. Repeated runs of one question are not treated as independent evidence.
- **Leakage audit.** It found that the test split had been observed in 30 runs and shares documents with dev. So test is reported as a *historical regression benchmark*, not as validation.

## 4. Observed failure modes

| Failure | Evidence | What it taught |
|---|---|---|
| A crude decline rule | The word-overlap rule turned away 15 of 44 insurance questions the documents answer | Abstention needs its own logic and its own metric |
| Dev-only gains | The reranker led dev by 5 to 8 points of recall, then fell behind structured search on test. Hand-written synonyms gained 9 and 18 dev points and 0 on test | Small dev sets reward fitting; a held-out check is mandatory |
| Vocabulary mismatch | "keep" against "retained"; "decide on its own" against "review and approval of the quality control unit" | Plain-language questions miss regulatory wording |
| Weak lexical verification | On 408 constructed claims, a word-level checker accepted 109 of 150 unsupported claims (negations, swapped obligations) | A quote that exists is not a claim that follows |
| Over-strict semantic verification | An LLM verifier alone lowered correct answers from 65 to 58 of 73; a stronger model judged 24 of the 29 rejected claims supported | Verification can cost more correct answers than it saves |
| Persistent answering failures | Six questions stayed wrong even when given the gold evidence | The remaining bottleneck is answering, not retrieval |
| Benchmark leakage | A claim benchmark split leaked across passages and had to be re-split by source passage | Split by the unit that carries information |

## 5. Architectural improvements

| Change | Measured effect |
|---|---|
| Separate retriever and answerer, composed per system | Any retriever can feed any answerer; diagnosis with an oracle retriever |
| Deterministic evidence answerer with a reference check | Insurance test 8 → 12 of 23 correct; no answerable question declined |
| Document title prepended to each embedded window | Helped both collections on dev; held on test |
| Grounded answerer (Claude Haiku 5.5) with claims, verbatim quotes and code-side checks | Test: FDA 26 of 35, insurance 22 of 23. Questions it should decline but answered: 8 of 9 → 2 of 9. Citation precision 24–26% → 68–73% |
| Inverted-index BM25 engine, optional pgvector backend | Identical rankings; 200× faster keyword search at 100k sections; 0.25 s per question at 1M sections; HNSW finds 99% of the exact top 10 |
| Bounded execution | Call budget, timeouts, retries, and a spending cap reserved before each call; all phase 4 experiments cost $2.04 under a $5 cap |

**The result is configuration A:** hybrid retrieval with title context, plus the grounded answerer. On development data it answered 190 of 219 question-runs correctly.

## 6. Rejected approaches

| Approach | Why it was rejected |
|---|---|
| Cross-encoder reranking | Dev gains didn't hold on test; reranking all passages lost evidence |
| Larger embedding model | At most one question per collection, at 3.5× the embedding time |
| Query rewriting and multi-query | More evidence retrieved, identical end-to-end accuracy, one adversarial case broken |
| Evidence planning | No clear gain; lost a document on a multi-document question |
| Escalation to a stronger model | 15 vs 16 correct of 18 escalated questions, at 11× the cost |
| Semantic verification alone | Removed more correct claims than wrong ones |

**Configuration E** combines verification, repair, a completeness check and one follow-up search. It is the most promising addition: +1.33 correct per run of 73 on identical answers, and 0 of 45 runs answered that should have been declined. But the gain is not statistically significant (sign test p = 0.45), so E is frozen for independent validation rather than adopted. Every rejected option stays in the code and the experiment log, with the conditions that would reopen it ([ARCHITECTURE_DECISION.md](ARCHITECTURE_DECISION.md)).

## 7. Cost and latency tradeoffs

| | Cost per question | Median latency | p95 latency | Model calls |
|---|---|---|---|---|
| Evidence answerer (no model) | $0 | 7 ms | 13 ms | 0 |
| A | about $0.0016 | about 5 s | about 14 s | 1.1 |
| E | about $0.0030 | about 13 s | 27–39 s | 4.3–4.8 |

At development rates, A costs about $1.60 per thousand questions and E about $3. For an interactive tool, the bigger difference is the tail: E's p95 is two to three times A's. Retrieval itself is milliseconds. A stronger model was the expensive option that didn't pay: 11× the cost for no gain on the questions it was given.

## 8. Deployment considerations

What a supervised pilot would need beyond this prototype:

- **Data handling.** A and E send retrieved passages to a hosted model. An organization's own documents would need a data-processing agreement and an appropriate retention setting with the provider, or a local model, which is not yet measured here. A policy gateway for tokenization, policy enforcement and an audit log is planned ([Secure Agent Platform](https://github.com/mitchellkunar-cmd/secure-agent-platform)).
- **Access control.** The optional PostgreSQL backend enforces tenants and access groups with row-level security. A deployment also needs authentication, authorization in the application layer, and a cross-tenant leakage test suite.
- **Human review.** High-stakes answers should go to a reviewer. The blind review interface and the label store are the start of that workflow.
- **Corpus operations.** Regulations change by edition and warning letters arrive weekly. Documents, versions and passages are hashed, and results record which corpus version produced them ([CORPUS_VERSIONS.md](CORPUS_VERSIONS.md)).
- **Monitoring.** Track the decline rate, the rate of answers with limitations, the verification rejection rate, cost, and latency percentiles, broken down by collection.
- **Security.** Injection resistance has been observed on a few cases, not proven. A threat model and an external review are prerequisites ([SECURITY.md](SECURITY.md)).
- **Not included:** a hosted service, authentication, rate limiting beyond the demo's live-mode cap, and high availability.

## 9. Remaining validation requirements

Specified in advance in [VALIDATION_SPEC.md](VALIDATION_SPEC.md), so the bar can't move after the results are seen:

- **The set:** about 300 independently written questions (150 per collection), at least 100 of which should be declined, written by qualified people other than the system's builder.
- **Runs:** the frozen configurations, at least 5 runs each, with question-clustered intervals.
- **Bars for a supervised pilot:**
  - false answers: point estimate below 5%, upper 95% bound below 10%;
  - answerable questions answered correctly: at least 85%, lower 95% bound at least 80%;
  - false declines: at most 10%;
  - material claims unsupported under a human-calibrated check: below 2%;
  - multi-document evidence completeness: at least 90%;
  - cross-tenant leakage: 0.
- **Human labels:** to calibrate the scorer and the verifier before their verdicts count.

Until then, the numbers in this repository describe a carefully measured prototype, not a validated system.
