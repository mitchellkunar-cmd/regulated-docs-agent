# Regulated Documents Agent

Source-cited answers over regulated documents, with vector, vectorless and hybrid retrieval measured against each other on a labeled eval set.

> **Status: in progress.** The eval harness and project structure are in place. Retrieval, the agent and the results table come next. The plan is below, and the results table will go here once there are real numbers.

## Where the requirement came from

This project started from a requirement raised by a client in FDA-regulated (GMP) manufacturing. Their quality team spends hours tracing answers back to the regulation before an inspection, and a tool that answers without a citation is no use to them: an inspector asks "where does it say that?" The client isn't named, and none of their documents or data are used here. Everything is built on public records, so anyone can rerun it and check the numbers.

## The scenario

**The quality team** is preparing for an FDA inspection. Their answers are spread across the drug cGMP regulations (21 CFR Part 211), the device quality system regulation (Part 820) and years of warning letters FDA sent to other manufacturers. They want to ask questions like these and get answers that cite the exact section:

- What does Part 211 require when a batch fails its specifications?
- Which warning letters cited inadequate investigations under 211.192, and what did FDA say was missing?
- Part 820 changed on February 2, 2026. Which version applies to a corrective action opened in 2025?

**The finance and risk team** has a different problem. A flood has reached the plant's warehouse, and they need to know what the federal flood policy covers before they file a claim:

- Are raw materials and finished goods stored in the basement covered?
- What does the policy require us to do, and by when, to file a proof of loss?
- Is the loss of product we can't ship until it's released covered?

The second set of questions runs through the same pipeline with only its domain file changed, which shows the approach carries over to a different kind of document. The two teams also meet in the middle: whether flood-exposed product can still be released is a cGMP question, and whether its loss is covered is an insurance one.

**Success means** a correct answer with a citation to the right section, or a clear "the documents don't say" when they don't. A confident wrong answer about a regulation or a policy is worse than no answer.

## The documents

All public U.S. government records. `scripts/fetch_corpus.py` downloads them, and the committed manifests in `corpus/` list each source URL with a SHA-256 hash, so the exact set can be rebuilt.

| Domain | Documents | Source |
|---|---|---|
| FDA manufacturing | 21 CFR Part 211 and Part 820 (2025 annual edition, which holds both the old Quality System Regulation and the Quality Management System Regulation that replaced it) | govinfo.gov |
| FDA manufacturing | 25 drug warning letters citing 211.192 and 15 device warning letters citing 820.100 | fda.gov |
| Insurance | Standard Flood Insurance Policy: General Property, Dwelling and Residential Condominium forms (44 CFR Part 61, App. A), plus the program definitions and coverage rules (Parts 59 and 61) | govinfo.gov |

## How it will be measured

The eval set is built first, so every change is measured:

- **About 100 labeled questions:** single-document, multi-document, table-heavy, cross-reference, and questions the documents can't answer.
- **Retrieval scored separately from answers.** Recall@5 shows whether the right passage was found at all. Answer accuracy and citation precision show whether the model used it correctly. A wrong answer can be traced to one or the other.
- **Abstention.** The agent must decline unanswerable questions, and that's scored too.
- **A validated judge.** The LLM judge is checked against hand labels, and its true-positive and true-negative rates are reported. A judge that passes everything isn't trusted.
- **Latency and cost.** p50 and p95 latency and cost per query, for each strategy.
- **Evals gate CI.** A change that drops the scores fails the build.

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
domains/            one YAML file per document domain
src/rdagent/evals/  eval schema, metrics, judge validation, report table
src/rdagent/        domain config, model client, retrieval interface
tests/              unit tests (no API calls)
```

## Run the tests

```bash
pip install -e ".[dev]"
pytest
```

## License

[MIT](LICENSE)
