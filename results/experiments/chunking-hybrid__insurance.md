## chunking-hybrid — insurance (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 15/21 | 38.0 | 73.2 | 75.9 | 89.8 | 94.4 | 0.638 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 10.5 |  |
| ctx-title | 17/21 | 49.1 | 77.8 | 80.6 | 88.9 | 94.4 | 0.747 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 13.3 | +2 ins-022 ins-032 / -0  |
| ctx-title-defs | 19/21 | 51.8 | 83.3 | 91.7 | 100.0 | 94.4 | 0.765 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 12.5 | +4 ins-020 ins-022 ins-029 ins-032 / -0  |
| w120-s60 | 15/21 | 43.5 | 70.4 | 75.9 | 91.7 | 94.4 | 0.671 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 12.3 | +0  / -0  |
| boost | 16/21 | 43.5 | 75.9 | 87.0 | 92.6 | 94.4 | 0.696 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 10.8 | +1 ins-032 / -0  |
| ctx-title-boost | 17/21 | 46.3 | 77.8 | 80.6 | 83.3 | 94.4 | 0.704 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 10.8 | +2 ins-022 ins-032 / -0  |

- baseline: `hybrid+evidence`  — run 20261214T213323Z-hybrid+evidence-insurance-dev-7df15f
- ctx-title: `hybrid(ctx-title)+evidence` {"retriever": {"windows": {"context": "title"}}} — run 20261214T213324Z-hybrid(ctx-title)+evidence-insurance-dev-1d936c
- ctx-title-defs: `hybrid(ctx-title-defs)+evidence` {"retriever": {"windows": {"context": "title+defs"}}} — run 20261214T213326Z-hybrid(ctx-title-defs)+evidence-insurance-dev-c36758
- w120-s60: `hybrid(w120-s60)+evidence` {"retriever": {"windows": {"window": 120, "stride": 60}}} — run 20261214T213328Z-hybrid(w120-s60)+evidence-insurance-dev-ac9e7a
- boost: `hybrid(boost)+evidence` {"retriever": {"vector_prefilter": "boost"}} — run 20261214T213330Z-hybrid(boost)+evidence-insurance-dev-5fce04
- ctx-title-boost: `hybrid(ctx-title-boost)+evidence` {"retriever": {"windows": {"context": "title"}, "vector_prefilter": "boost"}} — run 20261214T213331Z-hybrid(ctx-title-boost)+evidence-insurance-dev-379547
