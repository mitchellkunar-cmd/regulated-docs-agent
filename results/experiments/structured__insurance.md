## structured — insurance (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 16/21 | 43.5 | 77.8 | 86.1 | 91.7 | 100.0 | 0.666 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 0.3 |  |
| prefilter | 16/21 | 43.5 | 77.8 | 80.6 | 86.1 | 94.4 | 0.655 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 0.3 | +0  / -0  |
| cap-off | 16/21 | 43.5 | 77.8 | 83.3 | 97.2 | 97.2 | 0.673 | 83.3 (n=3) | 83.3 | 0/3 | 0.0 | 0.3 | +0  / -0  |
| cap-2 | 16/21 | 43.5 | 77.8 | 83.3 | 83.3 | 100.0 | 0.659 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 0.3 | +0  / -0  |
| cap-4 | 16/21 | 43.5 | 77.8 | 86.1 | 94.4 | 100.0 | 0.673 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 0.3 | +0  / -0  |
| cap-dynamic | 16/21 | 43.5 | 77.8 | 83.3 | 97.2 | 97.2 | 0.673 | 83.3 (n=3) | 83.3 | 0/3 | 0.0 | 0.3 | +0  / -0  |
| allocate-2 | 16/21 | 43.5 | 77.8 | 86.1 | 91.7 | 100.0 | 0.666 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 0.3 | +0  / -0  |
| allocate-3 | 16/21 | 43.5 | 77.8 | 86.1 | 91.7 | 100.0 | 0.666 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 0.3 | +0  / -0  |
| neighbors-1 | 16/21 | 43.5 | 63.0 | 83.3 | 94.4 | 94.4 | 0.626 | 100.0 (n=3) | 83.3 | 0/3 | 0.0 | 0.3 | +0  / -0  |
| neighbors-2 | 16/21 | 43.5 | 57.4 | 73.2 | 88.9 | 87.0 | 0.609 | 72.2 (n=3) | 83.3 | 0/3 | 0.0 | 0.3 | +0  / -0  |

- baseline: `structured+evidence`  — run 20261214T204718Z-structured+evidence-insurance-dev-a566f7
- prefilter: `structured(prefilter)+evidence` {"retriever": {"prefilter": true}} — run 20261214T204719Z-structured(prefilter)+evidence-insurance-dev-58ee8c
- cap-off: `structured(cap-off)+evidence` {"retriever": {"max_per_doc": null}} — run 20261214T204719Z-structured(cap-off)+evidence-insurance-dev-665a7d
- cap-2: `structured(cap-2)+evidence` {"retriever": {"max_per_doc": 2}} — run 20261214T204719Z-structured(cap-2)+evidence-insurance-dev-c51bd7
- cap-4: `structured(cap-4)+evidence` {"retriever": {"max_per_doc": 4}} — run 20261214T204720Z-structured(cap-4)+evidence-insurance-dev-49e935
- cap-dynamic: `structured(cap-dynamic)+evidence` {"retriever": {"max_per_doc": "dynamic"}} — run 20261214T204720Z-structured(cap-dynamic)+evidence-insurance-dev-c9e00e
- allocate-2: `structured(allocate-2)+evidence` {"retriever": {"allocate": 2}} — run 20261214T204721Z-structured(allocate-2)+evidence-insurance-dev-a3fec0
- allocate-3: `structured(allocate-3)+evidence` {"retriever": {"allocate": 3}} — run 20261214T204721Z-structured(allocate-3)+evidence-insurance-dev-bbd29d
- neighbors-1: `structured(neighbors-1)+evidence` {"retriever": {"neighbors": 1}} — run 20261214T204721Z-structured(neighbors-1)+evidence-insurance-dev-d6098a
- neighbors-2: `structured(neighbors-2)+evidence` {"retriever": {"neighbors": 2}} — run 20261214T204722Z-structured(neighbors-2)+evidence-insurance-dev-bd28e7
