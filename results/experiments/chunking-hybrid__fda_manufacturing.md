## chunking-hybrid — fda_manufacturing (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 27/34 | 62.1 | 86.2 | 86.2 | 91.4 | 94.8 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 11.1 |  |
| ctx-title | 29/34 | 70.7 | 89.7 | 91.4 | 94.8 | 94.8 | 0.871 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 11.1 | +2 fda-006 fda-040 / -0  |
| ctx-title-defs | 27/34 | 58.6 | 84.5 | 86.2 | 89.7 | 91.4 | 0.789 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 11.2 | +0  / -0  |
| w120-s60 | 28/34 | 62.1 | 89.7 | 93.1 | 93.1 | 98.3 | 0.823 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 11.3 | +1 fda-006 / -0  |
| boost | 27/34 | 62.1 | 84.5 | 87.9 | 91.4 | 94.8 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 11.2 | +0  / -0  |
| ctx-title-boost | 29/34 | 70.7 | 87.9 | 91.4 | 94.8 | 94.8 | 0.871 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 11.2 | +2 fda-006 fda-040 / -0  |

- baseline: `hybrid+evidence`  — run 20261214T213306Z-hybrid+evidence-fda_manufacturing-dev-1a2678
- ctx-title: `hybrid(ctx-title)+evidence` {"retriever": {"windows": {"context": "title"}}} — run 20261214T213309Z-hybrid(ctx-title)+evidence-fda_manufacturing-dev-cda390
- ctx-title-defs: `hybrid(ctx-title-defs)+evidence` {"retriever": {"windows": {"context": "title+defs"}}} — run 20261214T213312Z-hybrid(ctx-title-defs)+evidence-fda_manufacturing-dev-8ffdb7
- w120-s60: `hybrid(w120-s60)+evidence` {"retriever": {"windows": {"window": 120, "stride": 60}}} — run 20261214T213315Z-hybrid(w120-s60)+evidence-fda_manufacturing-dev-c42d26
- boost: `hybrid(boost)+evidence` {"retriever": {"vector_prefilter": "boost"}} — run 20261214T213318Z-hybrid(boost)+evidence-fda_manufacturing-dev-d44240
- ctx-title-boost: `hybrid(ctx-title-boost)+evidence` {"retriever": {"windows": {"context": "title"}, "vector_prefilter": "boost"}} — run 20261214T213321Z-hybrid(ctx-title-boost)+evidence-fda_manufacturing-dev-10274c
