## chunking — insurance (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 13/21 | 11.1 | 44.4 | 66.7 | 66.7 | 85.2 | 0.353 | 61.1 (n=3) | 61.1 | 0/3 | 0.0 | 12.4 |  |
| ctx-title | 16/21 | 35.2 | 74.1 | 78.7 | 83.3 | 84.3 | 0.648 | 55.6 (n=3) | 55.6 | 0/3 | 0.0 | 11.3 | +4 ins-014 ins-015 ins-029 ins-032 / -1 ins-025 |
| ctx-heading-defs | 12/21 | 11.1 | 44.4 | 61.1 | 65.7 | 76.8 | 0.320 | 44.4 (n=3) | 33.3 | 0/3 | 0.0 | 11.8 | +0  / -1 ins-025 |
| ctx-title-defs | 17/21 | 43.5 | 78.7 | 80.6 | 88.9 | 86.1 | 0.681 | 66.7 (n=3) | 66.7 | 0/3 | 0.0 | 9.6 | +5 ins-014 ins-015 ins-022 ins-029 ins-032 / -1 ins-025 |

- baseline: `vector+evidence`  — run 20261214T213144Z-vector+evidence-insurance-dev-329b75
- ctx-title: `vector(ctx-title)+evidence` {"retriever": {"windows": {"context": "title"}}} — run 20261214T213146Z-vector(ctx-title)+evidence-insurance-dev-5fe08b
- ctx-heading-defs: `vector(ctx-heading-defs)+evidence` {"retriever": {"windows": {"context": "heading+defs"}}} — run 20261214T213220Z-vector(ctx-heading-defs)+evidence-insurance-dev-035b59
- ctx-title-defs: `vector(ctx-title-defs)+evidence` {"retriever": {"windows": {"context": "title+defs"}}} — run 20261214T213301Z-vector(ctx-title-defs)+evidence-insurance-dev-c299e3
