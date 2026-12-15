## embedders — fda_manufacturing (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 26/34 | 63.8 | 79.3 | 86.2 | 93.1 | 91.4 | 0.840 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 11.4 |  |
| bge-base | 26/34 | 67.2 | 86.2 | 87.9 | 91.4 | 91.4 | 0.866 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 209.1 | +1 fda-040 / -1 fda-043 |
| bge-base-i | 26/34 | 56.9 | 82.8 | 86.2 | 94.8 | 89.7 | 0.799 | 75.0 (n=4) | 75.0 | 3/5 | 0.0 | 563.1 | +1 fda-040 / -1 fda-043 |

- baseline: `vector+evidence`  — run 20261214T213420Z-vector+evidence-fda_manufacturing-dev-aa70b1
- bge-base: `vector(bge-base)+evidence` {"retriever": {"embedder": "bge-base"}} — run 20261214T214701Z-vector(bge-base)+evidence-fda_manufacturing-dev-94b8fa
- bge-base-i: `vector(bge-base-i)+evidence` {"retriever": {"embedder": "bge-base-i"}} — run 20261214T214717Z-vector(bge-base-i)+evidence-fda_manufacturing-dev-738b4f
