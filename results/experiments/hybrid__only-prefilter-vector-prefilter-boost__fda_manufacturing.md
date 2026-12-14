## hybrid — fda_manufacturing (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 27/34 | 62.1 | 86.2 | 86.2 | 91.4 | 94.8 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 65.0 |  |
| prefilter-vector | 26/34 | 62.1 | 84.5 | 86.2 | 91.4 | 93.1 | 0.804 | 75.0 (n=4) | 75.0 | 3/5 | 0.0 | 61.8 | +0  / -1 fda-038 |
| prefilter-boost | 27/34 | 62.1 | 84.5 | 87.9 | 91.4 | 94.8 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 47.0 | +0  / -0  |

- baseline: `hybrid+evidence`  — run 20261214T211319Z-hybrid+evidence-fda_manufacturing-dev-9e9c42
- prefilter-vector: `hybrid(prefilter-vector)+evidence` {"retriever": {"vector_prefilter": "vector"}} — run 20261214T211329Z-hybrid(prefilter-vector)+evidence-fda_manufacturing-dev-b799e3
- prefilter-boost: `hybrid(prefilter-boost)+evidence` {"retriever": {"vector_prefilter": "boost"}} — run 20261214T211336Z-hybrid(prefilter-boost)+evidence-fda_manufacturing-dev-6015b7
