## embedders-hybrid — insurance (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 15/21 | 38.0 | 73.2 | 75.9 | 89.8 | 94.4 | 0.638 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 160.7 |  |
| bge-base | 14/21 | 26.9 | 67.6 | 73.2 | 91.7 | 100.0 | 0.566 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 203.6 | +0  / -1 ins-015 |
| bge-small-title | 17/21 | 49.1 | 77.8 | 80.6 | 88.9 | 94.4 | 0.747 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 72.9 | +2 ins-022 ins-032 / -0  |
| bge-base-title | 18/21 | 46.3 | 77.8 | 86.1 | 94.4 | 100.0 | 0.697 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 233.3 | +4 ins-021 ins-022 ins-029 ins-032 / -1 ins-025 |

- baseline: `hybrid+evidence`  — run 20261214T221922Z-hybrid+evidence-insurance-dev-319671
- bge-base: `hybrid(bge-base)+evidence` {"retriever": {"embedder": "bge-base"}} — run 20261214T221932Z-hybrid(bge-base)+evidence-insurance-dev-eeda80
- bge-small-title: `hybrid(bge-small-title)+evidence` {"retriever": {"windows": {"context": "title"}}} — run 20261214T221942Z-hybrid(bge-small-title)+evidence-insurance-dev-d560b8
- bge-base-title: `hybrid(bge-base-title)+evidence` {"retriever": {"embedder": "bge-base", "windows": {"context": "title"}}} — run 20261214T222841Z-hybrid(bge-base-title)+evidence-insurance-dev-6a7495
