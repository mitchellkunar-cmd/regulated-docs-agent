## chunking — fda_manufacturing (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 26/34 | 63.8 | 79.3 | 86.2 | 93.1 | 91.4 | 0.840 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 13.4 |  |
| ctx-title | 28/34 | 75.9 | 84.5 | 87.9 | 98.3 | 94.8 | 0.913 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 12.8 | +2 fda-039 fda-046 / -0  |
| ctx-heading-defs | 23/34 | 51.7 | 70.7 | 74.1 | 82.8 | 81.0 | 0.717 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 14.7 | +0  / -3 fda-005 fda-010 fda-012 |
| ctx-title-defs | 26/34 | 60.3 | 79.3 | 82.8 | 89.7 | 91.4 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 13.5 | +1 fda-039 / -1 fda-005 |

- baseline: `vector+evidence`  — run 20261214T213111Z-vector+evidence-fda_manufacturing-dev-137be3
- ctx-title: `vector(ctx-title)+evidence` {"retriever": {"windows": {"context": "title"}}} — run 20261214T213113Z-vector(ctx-title)+evidence-fda_manufacturing-dev-712ff4
- ctx-heading-defs: `vector(ctx-heading-defs)+evidence` {"retriever": {"windows": {"context": "heading+defs"}}} — run 20261214T213127Z-vector(ctx-heading-defs)+evidence-fda_manufacturing-dev-33053d
- ctx-title-defs: `vector(ctx-title-defs)+evidence` {"retriever": {"windows": {"context": "title+defs"}}} — run 20261214T213142Z-vector(ctx-title-defs)+evidence-fda_manufacturing-dev-507525
