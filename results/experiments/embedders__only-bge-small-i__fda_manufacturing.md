## embedders — fda_manufacturing (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 26/34 | 63.8 | 79.3 | 86.2 | 93.1 | 91.4 | 0.840 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 11.4 |  |
| bge-small-i | 26/34 | 65.5 | 82.8 | 86.2 | 93.1 | 91.4 | 0.860 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 13.4 | +0  / -0  |

- baseline: `vector+evidence`  — run 20261214T213348Z-vector+evidence-fda_manufacturing-dev-087b70
- bge-small-i: `vector(bge-small-i)+evidence` {"retriever": {"embedder": "bge-small-i"}} — run 20261214T213350Z-vector(bge-small-i)+evidence-fda_manufacturing-dev-06c1d6
