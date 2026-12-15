## embedders — insurance (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 13/21 | 11.1 | 44.4 | 66.7 | 66.7 | 85.2 | 0.353 | 61.1 (n=3) | 61.1 | 0/3 | 0.0 | 127.1 |  |
| bge-base | 11/21 | 11.1 | 38.9 | 47.2 | 64.8 | 84.3 | 0.274 | 55.6 (n=3) | 27.8 | 0/3 | 0.0 | 399.4 | +0  / -2 ins-025 ins-027 |
| bge-base-i | 9/21 | 11.1 | 38.9 | 44.4 | 58.3 | 88.0 | 0.278 | 44.4 (n=3) | 44.4 | 0/3 | 0.0 | 384.0 | +0  / -4 ins-010 ins-013 ins-025 ins-027 |

- baseline: `vector+evidence`  — run 20261214T214745Z-vector+evidence-insurance-dev-33303b
- bge-base: `vector(bge-base)+evidence` {"retriever": {"embedder": "bge-base"}} — run 20261214T215641Z-vector(bge-base)+evidence-insurance-dev-b221a7
- bge-base-i: `vector(bge-base-i)+evidence` {"retriever": {"embedder": "bge-base-i"}} — run 20261214T215657Z-vector(bge-base-i)+evidence-insurance-dev-b63a6e
