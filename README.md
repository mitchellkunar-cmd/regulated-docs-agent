# Regulated Documents Agent

Source-cited answers over regulated documents, with vector, vectorless and hybrid retrieval measured against each other on a labeled eval set.

> **Status: in progress.** The eval harness and project structure are in place. Retrieval, the agent and the results table come next. The plan is below, and the results table will go here once there are real numbers.

## The engagement (simulated)

A quality and regulatory team at a contract manufacturer is preparing for an FDA inspection. Their answers are spread across the cGMP regulations (21 CFR Part 211), the device quality system regulation (Part 820), FDA guidance documents and years of warning letters sent to other manufacturers. They want to ask questions like these and get answers that cite the exact section:

- What does Part 211 require when a batch fails its specifications?
- Which warning letters cited inadequate investigations under 211.192, and what did FDA say was missing?
- What does Part 820 require for supplier controls, and how does the guidance interpret it?

This is a **simulated engagement**. Every document is public, and there's no client or client data. A second, smaller domain (sample commercial insurance policies) runs through the same pipeline with only its domain file changed, to show the approach carries over to new documents.

**Success means** a correct answer with a citation to the right section, or a clear "the documents don't say" when they don't. A confident wrong answer about a regulation is worse than no answer.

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
