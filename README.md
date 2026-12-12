# Regulated Documents Agent

Source-cited answers over regulated documents, with vector, vectorless and hybrid retrieval measured against each other on a labeled eval set.

> **Status: in progress.** The corpus, the eval set (113 labeled questions), the eval harness (tracing, audit ledger, CI regression gate) and five retrieval systems are built and measured. None reaches the 93% recall target on held-out questions yet; the results and the reasons are below. The answering agent comes next.

## Where the requirement came from

This project started from a requirement raised by a client in FDA-regulated (GMP) drug manufacturing. The client isn't named, and none of their documents or data are used here. Everything is built on public records, so anyone can rerun it and check the numbers.

## The scenario

**The quality team** is preparing for an FDA inspection. Their answers are spread across the drug cGMP regulations (21 CFR Parts 210 and 211) and years of warning letters FDA sent to other drug manufacturers. They want to ask questions like these and get answers that cite the exact section:

- What does Part 211 require when a batch fails its specifications?
- Which warning letters cited inadequate investigations under 211.192, and what did FDA say was missing?
- What records does Part 211 require for a batch, and how long must they be kept?

**The finance and risk team** has a different problem: a loss at the plant, and a claim to file. The loss might be a flood in the warehouse, a fire, or a refrigeration failure that takes product out of its temperature range. The plant carries a commercial package policy, plus a federal flood policy that its lender requires because the warehouse sits in a flood zone. The team asks questions like these:

- The flood shut the plant for three weeks. Is the lost income covered, and under which policy?
- A compressor failed and spoiled temperature-sensitive product. Which coverage pays, and does it matter that the alarm hadn't been tested?
- Product wasn't visibly damaged, but quality won't release it. Is that a covered loss?
- What do we have to do, and by when, to file a proof of loss?

The insurance questions run through the same pipeline with only the domain file changed, which shows the approach carries over to a different kind of document. The two teams also meet in the middle. 21 CFR 211.208 says product exposed to "natural disasters, fires, accidents, or equipment failures" can't be salvaged without lab testing and a premises inspection, and whether the product the quality unit rejects is a covered loss is an insurance question.

**Success means** a correct answer with a citation to the right section, or a clear "the documents don't say" when they don't. A confident wrong answer about a regulation or a policy is worse than no answer.

## The documents

Public records, plus one synthetic policy that is labeled as such. `scripts/fetch_corpus.py` downloads the public documents, and the committed manifests in `corpus/` list each source URL with a SHA-256 hash, so the exact set can be rebuilt. `python -m rdagent.ingest` splits them into 607 citable passages, committed in `corpus/passages/`.

| Domain | Documents | Source |
|---|---|---|
| FDA manufacturing | 21 CFR Parts 210 and 211, drug cGMP (2025 annual edition) | govinfo.gov |
| FDA manufacturing | 40 drug warning letters citing 211.192, investigations | fda.gov |
| Insurance | Standard Flood Insurance Policy: General Property, Dwelling and Residential Condominium forms (44 CFR Part 61, App. A), plus the program definitions and coverage rules (Parts 59 and 61) | govinfo.gov |
| Insurance | The standard fire insurance policies written into state law: New York Insurance Law §3404 and California Insurance Code §2071. Most U.S. property policies are built on them | State statutes, via FindLaw |
| Insurance | A commercial package policy written for this project, covering what the public documents don't: equipment breakdown, spoilage, business income and product recall. **Synthetic,** labeled in the document, and every question about it is tagged | `corpus/synthetic/` |

Standard industry policy forms are copyrighted, so they aren't used. State statutes and federal regulations are public domain.

## How it's measured

The eval set came first, so every later change is measured against it. The full design, and the failure each safeguard prevents, is in [docs/EVAL_DESIGN.md](docs/EVAL_DESIGN.md).

- **113 labeled questions** across both domains: single-document, multi-document, cross-reference, table and unanswerable. Each one names the passages that answer it and the facts a correct answer must state.
- **An answer key tied to the source.** Every required fact appears word for word in a cited passage, and every cited passage is pinned by hash. CI fails if either drifts.
- **Retrieval scored separately from answers.** Recall@5 shows whether the right passage was found. Facts covered and citation precision show whether it was used correctly.
- **Strict correctness.** An answer counts only if it states every required fact and cites a correct passage. An uncited claim can't be checked, so it can't be used.
- **Abstention.** About 15% of questions can't be answered from the documents, and some are traps. Declining them is scored.
- **A validated judge.** The LLM judge is trusted only after its true-positive and true-negative rates against hand labels both reach 90%.
- **Traces and an audit trail.** Each question gets an OpenTelemetry-style trace. Each run records the code, eval-set, corpus and config hashes. Runs, eval-set locks and baseline changes go into a hash-chained ledger.
- **A regression gate.** CI runs a baseline on every push and fails the build if any score drops.

## Results

The questions are split in half by a fixed hash: **dev** for tuning, **test** held out. Every system was tuned on dev only and run on test only after its settings were fixed. The run of all five on test is recorded in audit ledger entries 20 to 29. **Test is the honest number.** Recall@5 is the share of a question's answering sections found in the top five search results.

| Recall@5 | FDA dev | **FDA test** | Insurance dev | **Insurance test** |
|---|---|---|---|---|
| BM25 keyword baseline | 79.3% | 68.3% | 55.6% | 74.6% |
| Structured search | 82.8% | **81.7%** | 68.5% | 88.6% |
| Vector (local embeddings) | 86.2% | 66.7% | 66.7% | 72.8% |
| Hybrid (structured + vector) | 86.2% | 73.3% | 65.7% | **89.5%** |
| Hybrid + reranker | 91.4% | 75.0% | 76.9% | 80.7% |

| Held-out (test) | FDA answer accuracy | FDA abstention | Insurance answer accuracy | Insurance abstention | p50 latency, FDA |
|---|---|---|---|---|---|
| BM25 keyword baseline | 37.1% | 77.1% | 39.1% | 56.5% | <1 ms |
| Structured search | 60.0% | 82.9% | 26.1% | 52.2% | <1 ms |
| Vector | 48.6% | 74.3% | 30.4% | 39.1% | 5.9 ms |
| Hybrid | 57.1% | 80.0% | 34.8% | 39.1% | 7.8 ms |
| Hybrid + reranker | 54.3% | 82.9% | 34.8% | 43.5% | 4.6 s |

All five run locally with no API calls, so cost is $0. No model writes the answers yet: an answer quotes the top passages, so answer accuracy here mostly reflects retrieval.

**What the numbers say:**

- **The reranker looked best on dev and wasn't on test.** It led dev by 5 to 8 points and then fell behind structured search on FDA and behind hybrid on insurance. With 29 answerable FDA dev questions and 18 insurance, one question moves recall by 3 to 6 points, so a dev lead of that size isn't reliable evidence. This is what the held-out split is for: reporting the dev number would have overstated the reranker by 16 points on FDA.
- **Structure beats embeddings on regulations.** FDA questions name sections and companies, and structured search goes straight to them. Vector search alone was the weakest system on FDA test.
- **On insurance, hybrid and structured search are tied.** 89.5% vs 88.6% is less than one question apart on 19 answerable test questions, so adding embeddings neither clearly helped nor hurt.
- **No system reaches 93%.** The best are 81.7% on FDA (structured) and 89.5% on insurance (hybrid). The remaining misses are mostly vocabulary ("visual and smell check" vs "organoleptic") and long statute sections outranking the specific clause. The small CPU reranker model misreads policy language.
- **A stronger reranker didn't help.** jina-reranker-v1-turbo scored worse than the current one on dev in both domains, so it was rejected without spending a test run ([v0.2.1](docs/releases/v0.2.1.md)). The vocabulary gap is being worked on directly next.

**How each system works:**

- **Structured search** goes straight to a cited section, routes a question that names a document (a company, "the New York policy") to it, weights headings above body text, and keeps one document from crowding out the rest.
- **Vector search** embeds overlapping ~160-word windows of each section with BAAI's bge-small-en-v1.5 (fastembed's quantized ONNX build, on CPU).
- **Hybrid** merges the structured and vector rankings with reciprocal rank fusion, then keeps one copy of passages whose text is nearly identical across documents, such as the same clause in the three flood policy forms.
- **The reranker** re-scores the top 20 hybrid results with the ms-marco-MiniLM-L-6-v2 cross-encoder.

Version history and what changed: [CHANGELOG.md](CHANGELOG.md).

## Architecture

| Piece | Choice |
|---|---|
| Agent orchestration | Planned: LangGraph |
| Model | Planned: Claude, called through the [Secure Agent Platform](https://github.com/mitchellkunar-cmd/secure-agent-platform) gateway (tokenization, OPA policy, audit log), or directly |
| Vector retrieval | Built: local bge-small embeddings held in NumPy. Planned: Postgres with pgvector for larger corpora |
| Vectorless retrieval | Built: section lookup, document routing and fielded keyword search over the document structure |
| Hybrid | Built: reciprocal rank fusion, near-duplicate collapsing, optional cross-encoder reranking |
| Interface | Planned: FastAPI and a small web UI |
| Run it | Planned: Docker Compose |

## Layout

```
corpus/             manifests (sources and hashes), citable passages, the synthetic policy
domains/            one YAML file per document domain
evals/              the eval sets, their passage locks, gate thresholds, baselines, audit ledger
docs/               the eval design
scripts/            corpus fetcher
src/rdagent/        ingest, domain config, model client, retrieval interface
src/rdagent/evals/  schema, dataset checks, scoring, traces, runner, gate, audit ledger, CLI
src/rdagent/systems/ systems under test (the BM25 baseline so far)
tests/              unit tests (no API calls)
```

## Run it

```bash
pip install -e ".[dev]"
pytest
python -m rdagent.evals verify                              # check the eval sets against the corpus
python -m rdagent.evals run --system bm25-baseline --gate   # run the baseline and the regression gate
python -m rdagent.evals audit                               # verify the audit ledger
```

## License

[MIT](LICENSE)
