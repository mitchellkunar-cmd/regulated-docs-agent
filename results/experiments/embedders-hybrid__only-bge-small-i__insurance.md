## embedders-hybrid — insurance (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 15/21 | 38.0 | 73.2 | 75.9 | 89.8 | 94.4 | 0.638 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 12.8 |  |
| bge-small-i | 16/21 | 35.2 | 75.9 | 81.5 | 92.6 | 94.4 | 0.614 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 14.2 | +1 ins-020 / -0  |

- baseline: `hybrid+evidence`  — run 20261214T213403Z-hybrid+evidence-insurance-dev-de1459
- bge-small-i: `hybrid(bge-small-i)+evidence` {"retriever": {"embedder": "bge-small-i"}} — run 20261214T213405Z-hybrid(bge-small-i)+evidence-insurance-dev-b75820
