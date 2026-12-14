## hybrid — insurance (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 15/21 | 38.0 | 73.2 | 75.9 | 89.8 | 94.4 | 0.638 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 59.5 |  |
| prefilter-vector | 16/21 | 43.5 | 75.9 | 87.0 | 92.6 | 94.4 | 0.696 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 69.6 | +1 ins-032 / -0  |
| prefilter-boost | 16/21 | 43.5 | 75.9 | 87.0 | 92.6 | 94.4 | 0.696 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 48.3 | +1 ins-032 / -0  |

- baseline: `hybrid+evidence`  — run 20261214T211341Z-hybrid+evidence-insurance-dev-2dfd71
- prefilter-vector: `hybrid(prefilter-vector)+evidence` {"retriever": {"vector_prefilter": "vector"}} — run 20261214T211345Z-hybrid(prefilter-vector)+evidence-insurance-dev-eb4eff
- prefilter-boost: `hybrid(prefilter-boost)+evidence` {"retriever": {"vector_prefilter": "boost"}} — run 20261214T211350Z-hybrid(prefilter-boost)+evidence-insurance-dev-0e3c85
