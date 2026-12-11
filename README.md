# Regulated Documents Agent

Source-cited answers over regulated documents, with vector, vectorless and hybrid retrieval measured against each other on a labeled eval set.

> **Status: in progress.** The corpus, the eval set (113 labeled questions) and the eval harness with tracing, audit and a CI regression gate are built. A keyword-search baseline runs on every push. Vector, vectorless and hybrid retrieval and the agent come next.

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

Questions are split in half by a fixed hash: **dev** for tuning, **test** held out and only reported. The test column is the honest number. Recall@5 is the share of questions where the right section was in the top five search results.

| System | Domain | Recall@5, test | Recall@5, all | Answer accuracy, all | Abstention accuracy, all | Cost per query |
|---|---|---|---|---|---|---|
| BM25 baseline | FDA manufacturing | 68.3% | 73.7% | 42.0% | 73.9% | $0 |
| Structured search | FDA manufacturing | **81.7%** | 82.2% | 58.0% | 79.7% | $0 |
| BM25 baseline | Insurance | 74.6% | 65.3% | 36.4% | 59.1% | $0 |
| Structured search | Insurance | **88.6%** | 78.8% | 29.5% | 56.8% | $0 |

**Structured search** goes straight to a cited section, routes a question that names a document (a company, "the New York policy") to that document, weights headings above body text, and keeps one document from crowding out the others. Neither system uses a model. Their answers just quote the top passages, so answer accuracy here measures retrieval more than answering.

**The target is 93% recall@5 on test.** The remaining misses are mostly vocabulary: "visual and smell check" vs "organoleptic", "certificate of analysis" vs "report of analysis". Keyword methods can't bridge that, and the next step is semantic search. Version history: [CHANGELOG.md](CHANGELOG.md).

## Planned architecture

| Piece | Choice |
|---|---|
| Agent orchestration | LangGraph |
| Model | Claude, called through the [Secure Agent Platform](https://github.com/mitchellkunar-cmd/secure-agent-platform) gateway (tokenization, OPA policy, audit log), or directly |
| Vector retrieval | Embeddings in Postgres with pgvector |
| Vectorless retrieval | A structured index of documents and sections that the agent navigates directly, such as CFR section numbers, letter observations and guidance headings |
| Hybrid | Both, merged |
| Interface | FastAPI and a small web UI |
| Run it | Docker Compose |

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
