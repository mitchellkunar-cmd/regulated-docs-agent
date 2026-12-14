## hybrid — fda_manufacturing (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 27/34 | 62.1 | 86.2 | 86.2 | 91.4 | 94.8 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 10.5 |  |
| dedupe-off | 27/34 | 62.1 | 86.2 | 86.2 | 91.4 | 94.8 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 11.5 | +0  / -0  |
| dedupe-same-doc | 27/34 | 62.1 | 86.2 | 86.2 | 91.4 | 94.8 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 10.5 | +0  / -0  |
| dedupe-applicability | 27/34 | 62.1 | 86.2 | 86.2 | 91.4 | 94.8 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 10.7 | +0  / -0  |
| prefilter-vector | 26/34 | 62.1 | 84.5 | 86.2 | 91.4 | 93.1 | 0.804 | 75.0 (n=4) | 75.0 | 3/5 | 0.0 | 11.8 | +0  / -1 fda-038 |
| prefilter-both | 26/34 | 62.1 | 84.5 | 86.2 | 89.7 | 93.1 | 0.804 | 75.0 (n=4) | 75.0 | 3/5 | 0.0 | 10.5 | +0  / -1 fda-038 |
| cap-off | 27/34 | 62.1 | 86.2 | 86.2 | 94.8 | 94.8 | 0.807 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 9.4 | +0  / -0  |
| cap-dynamic | 27/34 | 62.1 | 86.2 | 86.2 | 94.8 | 94.8 | 0.807 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 12.9 | +0  / -0  |
| allocate-2 | 27/34 | 62.1 | 84.5 | 86.2 | 91.4 | 94.8 | 0.804 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 9.1 | +0  / -0  |
| neighbors-1 | 27/34 | 62.1 | 65.5 | 86.2 | 91.4 | 91.4 | 0.772 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 8.6 | +0  / -0  |

- baseline: `hybrid+evidence`  — run 20261214T204725Z-hybrid+evidence-fda_manufacturing-dev-9cdbd2
- dedupe-off: `hybrid(dedupe-off)+evidence` {"retriever": {"dedupe": "off"}} — run 20261214T204727Z-hybrid(dedupe-off)+evidence-fda_manufacturing-dev-fe0d54
- dedupe-same-doc: `hybrid(dedupe-same-doc)+evidence` {"retriever": {"dedupe": "same-doc"}} — run 20261214T204730Z-hybrid(dedupe-same-doc)+evidence-fda_manufacturing-dev-ff759b
- dedupe-applicability: `hybrid(dedupe-applicability)+evidence` {"retriever": {"dedupe": "applicability"}} — run 20261214T204732Z-hybrid(dedupe-applicability)+evidence-fda_manufacturing-dev-d39089
- prefilter-vector: `hybrid(prefilter-vector)+evidence` {"retriever": {"vector_prefilter": "vector"}} — run 20261214T204735Z-hybrid(prefilter-vector)+evidence-fda_manufacturing-dev-8c6a3a
- prefilter-both: `hybrid(prefilter-both)+evidence` {"retriever": {"vector_prefilter": "both"}} — run 20261214T204739Z-hybrid(prefilter-both)+evidence-fda_manufacturing-dev-9d05c5
- cap-off: `hybrid(cap-off)+evidence` {"retriever": {"max_per_doc": null}} — run 20261214T204741Z-hybrid(cap-off)+evidence-fda_manufacturing-dev-1bcc84
- cap-dynamic: `hybrid(cap-dynamic)+evidence` {"retriever": {"max_per_doc": "dynamic"}} — run 20261214T204744Z-hybrid(cap-dynamic)+evidence-fda_manufacturing-dev-b549c5
- allocate-2: `hybrid(allocate-2)+evidence` {"retriever": {"allocate": 2}} — run 20261214T204747Z-hybrid(allocate-2)+evidence-fda_manufacturing-dev-d45307
- neighbors-1: `hybrid(neighbors-1)+evidence` {"retriever": {"neighbors": 1}} — run 20261214T204749Z-hybrid(neighbors-1)+evidence-fda_manufacturing-dev-b3ebc3
