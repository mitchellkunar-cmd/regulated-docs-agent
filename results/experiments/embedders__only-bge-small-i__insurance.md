## embedders — insurance (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 13/21 | 11.1 | 44.4 | 66.7 | 66.7 | 85.2 | 0.353 | 61.1 (n=3) | 61.1 | 0/3 | 0.0 | 11.9 |  |
| bge-small-i | 13/21 | 16.7 | 30.6 | 52.8 | 72.2 | 82.4 | 0.339 | 44.4 (n=3) | 44.4 | 0/3 | 0.0 | 15.7 | +0  / -0  |

- baseline: `vector+evidence`  — run 20261214T213352Z-vector+evidence-insurance-dev-b702b0
- bge-small-i: `vector(bge-small-i)+evidence` {"retriever": {"embedder": "bge-small-i"}} — run 20261214T213353Z-vector(bge-small-i)+evidence-insurance-dev-ff185f
