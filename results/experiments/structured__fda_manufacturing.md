## structured — fda_manufacturing (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 28/34 | 62.1 | 89.7 | 91.4 | 91.4 | 98.3 | 0.806 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 0.3 |  |
| prefilter | 27/34 | 62.1 | 87.9 | 89.7 | 89.7 | 96.5 | 0.806 | 75.0 (n=4) | 62.5 | 3/5 | 0.0 | 0.3 | +0  / -1 fda-038 |
| cap-off | 28/34 | 62.1 | 89.7 | 91.4 | 94.8 | 98.3 | 0.810 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 0.3 | +0  / -0  |
| cap-2 | 27/34 | 62.1 | 86.2 | 87.9 | 87.9 | 98.3 | 0.794 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 0.3 | +0  / -1 fda-059 |
| cap-4 | 28/34 | 62.1 | 89.7 | 91.4 | 91.4 | 98.3 | 0.806 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 0.3 | +0  / -0  |
| cap-dynamic | 28/34 | 62.1 | 89.7 | 91.4 | 94.8 | 98.3 | 0.810 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 0.3 | +0  / -0  |
| allocate-2 | 28/34 | 62.1 | 87.9 | 91.4 | 91.4 | 98.3 | 0.806 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 0.3 | +0  / -0  |
| allocate-3 | 28/34 | 62.1 | 86.2 | 91.4 | 91.4 | 98.3 | 0.806 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 0.3 | +0  / -0  |
| neighbors-1 | 28/34 | 62.1 | 65.5 | 89.7 | 91.4 | 96.5 | 0.772 | 75.0 (n=4) | 75.0 | 3/5 | 0.0 | 0.3 | +0  / -0  |
| neighbors-2 | 26/34 | 62.1 | 65.5 | 77.6 | 91.4 | 93.1 | 0.767 | 75.0 (n=4) | 75.0 | 3/5 | 0.0 | 0.3 | +0  / -2 fda-039 fda-051 |

- baseline: `structured+evidence`  — run 20261214T204712Z-structured+evidence-fda_manufacturing-dev-c2570d
- prefilter: `structured(prefilter)+evidence` {"retriever": {"prefilter": true}} — run 20261214T204713Z-structured(prefilter)+evidence-fda_manufacturing-dev-2f0087
- cap-off: `structured(cap-off)+evidence` {"retriever": {"max_per_doc": null}} — run 20261214T204713Z-structured(cap-off)+evidence-fda_manufacturing-dev-758bc2
- cap-2: `structured(cap-2)+evidence` {"retriever": {"max_per_doc": 2}} — run 20261214T204714Z-structured(cap-2)+evidence-fda_manufacturing-dev-7055b2
- cap-4: `structured(cap-4)+evidence` {"retriever": {"max_per_doc": 4}} — run 20261214T204715Z-structured(cap-4)+evidence-fda_manufacturing-dev-1a134e
- cap-dynamic: `structured(cap-dynamic)+evidence` {"retriever": {"max_per_doc": "dynamic"}} — run 20261214T204715Z-structured(cap-dynamic)+evidence-fda_manufacturing-dev-399383
- allocate-2: `structured(allocate-2)+evidence` {"retriever": {"allocate": 2}} — run 20261214T204716Z-structured(allocate-2)+evidence-fda_manufacturing-dev-21eaf9
- allocate-3: `structured(allocate-3)+evidence` {"retriever": {"allocate": 3}} — run 20261214T204716Z-structured(allocate-3)+evidence-fda_manufacturing-dev-da040f
- neighbors-1: `structured(neighbors-1)+evidence` {"retriever": {"neighbors": 1}} — run 20261214T204717Z-structured(neighbors-1)+evidence-fda_manufacturing-dev-ef7d6c
- neighbors-2: `structured(neighbors-2)+evidence` {"retriever": {"neighbors": 2}} — run 20261214T204718Z-structured(neighbors-2)+evidence-fda_manufacturing-dev-127a9b
