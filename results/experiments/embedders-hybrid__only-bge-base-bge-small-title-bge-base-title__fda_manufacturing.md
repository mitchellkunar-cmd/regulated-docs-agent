## embedders-hybrid — fda_manufacturing (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 27/34 | 62.1 | 86.2 | 86.2 | 91.4 | 94.8 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 11.7 |  |
| bge-base | 28/34 | 67.2 | 87.9 | 87.9 | 91.4 | 87.9 | 0.839 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 29.8 | +1 fda-040 / -0  |
| bge-small-title | 29/34 | 70.7 | 89.7 | 91.4 | 94.8 | 94.8 | 0.871 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 181.2 | +2 fda-006 fda-040 / -0  |
| bge-base-title | 30/34 | 67.2 | 93.1 | 94.8 | 94.8 | 98.3 | 0.859 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 251.2 | +3 fda-006 fda-022 fda-040 / -0  |

- baseline: `hybrid+evidence`  — run 20261214T215733Z-hybrid+evidence-fda_manufacturing-dev-aa787d
- bge-base: `hybrid(bge-base)+evidence` {"retriever": {"embedder": "bge-base"}} — run 20261214T215737Z-hybrid(bge-base)+evidence-fda_manufacturing-dev-869e83
- bge-small-title: `hybrid(bge-small-title)+evidence` {"retriever": {"windows": {"context": "title"}}} — run 20261214T215745Z-hybrid(bge-small-title)+evidence-fda_manufacturing-dev-d0e0ff
- bge-base-title: `hybrid(bge-base-title)+evidence` {"retriever": {"embedder": "bge-base", "windows": {"context": "title"}}} — run 20261214T221906Z-hybrid(bge-base-title)+evidence-fda_manufacturing-dev-0153e9
