## embedders-hybrid — fda_manufacturing (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 27/34 | 62.1 | 86.2 | 86.2 | 91.4 | 94.8 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 10.9 |  |
| bge-small-i | 27/34 | 58.6 | 86.2 | 86.2 | 93.1 | 94.8 | 0.791 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 14.1 | +0  / -0  |

- baseline: `hybrid+evidence`  — run 20261214T213358Z-hybrid+evidence-fda_manufacturing-dev-722d70
- bge-small-i: `hybrid(bge-small-i)+evidence` {"retriever": {"embedder": "bge-small-i"}} — run 20261214T213401Z-hybrid(bge-small-i)+evidence-fda_manufacturing-dev-503f01
