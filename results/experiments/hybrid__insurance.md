## hybrid — insurance (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 15/21 | 38.0 | 73.2 | 75.9 | 89.8 | 94.4 | 0.638 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 8.5 |  |
| dedupe-off | 15/21 | 38.0 | 73.2 | 75.9 | 89.8 | 94.4 | 0.638 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 9.8 | +0  / -0  |
| dedupe-same-doc | 15/21 | 38.0 | 73.2 | 75.9 | 89.8 | 94.4 | 0.638 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 11.0 | +0  / -0  |
| dedupe-applicability | 15/21 | 38.0 | 73.2 | 75.9 | 89.8 | 94.4 | 0.638 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 10.2 | +0  / -0  |
| prefilter-vector | 16/21 | 43.5 | 75.9 | 87.0 | 92.6 | 94.4 | 0.696 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 10.3 | +1 ins-032 / -0  |
| prefilter-both | 16/21 | 43.5 | 75.9 | 84.3 | 87.0 | 94.4 | 0.687 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 10.8 | +1 ins-032 / -0  |
| cap-off | 14/21 | 38.0 | 73.2 | 75.9 | 97.2 | 94.4 | 0.641 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 10.6 | +0  / -1 ins-025 |
| cap-dynamic | 14/21 | 38.0 | 73.2 | 75.9 | 100.0 | 94.4 | 0.641 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 18.6 | +0  / -1 ins-025 |
| allocate-2 | 15/21 | 38.0 | 70.4 | 78.7 | 89.8 | 94.4 | 0.642 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 12.1 | +0  / -0  |
| neighbors-1 | 15/21 | 38.0 | 57.4 | 75.9 | 89.8 | 94.4 | 0.588 | 100.0 (n=3) | 100.0 | 0/3 | 0.0 | 11.1 | +0  / -0  |

- baseline: `hybrid+evidence`  — run 20261214T204750Z-hybrid+evidence-insurance-dev-2369bb
- dedupe-off: `hybrid(dedupe-off)+evidence` {"retriever": {"dedupe": "off"}} — run 20261214T204752Z-hybrid(dedupe-off)+evidence-insurance-dev-fd9778
- dedupe-same-doc: `hybrid(dedupe-same-doc)+evidence` {"retriever": {"dedupe": "same-doc"}} — run 20261214T204753Z-hybrid(dedupe-same-doc)+evidence-insurance-dev-f0074f
- dedupe-applicability: `hybrid(dedupe-applicability)+evidence` {"retriever": {"dedupe": "applicability"}} — run 20261214T204754Z-hybrid(dedupe-applicability)+evidence-insurance-dev-3cc49b
- prefilter-vector: `hybrid(prefilter-vector)+evidence` {"retriever": {"vector_prefilter": "vector"}} — run 20261214T204756Z-hybrid(prefilter-vector)+evidence-insurance-dev-adefa6
- prefilter-both: `hybrid(prefilter-both)+evidence` {"retriever": {"vector_prefilter": "both"}} — run 20261214T204757Z-hybrid(prefilter-both)+evidence-insurance-dev-f77034
- cap-off: `hybrid(cap-off)+evidence` {"retriever": {"max_per_doc": null}} — run 20261214T204758Z-hybrid(cap-off)+evidence-insurance-dev-9c0654
- cap-dynamic: `hybrid(cap-dynamic)+evidence` {"retriever": {"max_per_doc": "dynamic"}} — run 20261214T204800Z-hybrid(cap-dynamic)+evidence-insurance-dev-4a0b44
- allocate-2: `hybrid(allocate-2)+evidence` {"retriever": {"allocate": 2}} — run 20261214T204801Z-hybrid(allocate-2)+evidence-insurance-dev-0559c8
- neighbors-1: `hybrid(neighbors-1)+evidence` {"retriever": {"neighbors": 1}} — run 20261214T204803Z-hybrid(neighbors-1)+evidence-insurance-dev-57ed72
