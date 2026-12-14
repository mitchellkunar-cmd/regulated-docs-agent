## chunking — insurance (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 13/21 | 11.1 | 44.4 | 66.7 | 66.7 | 85.2 | 0.353 | 61.1 (n=3) | 61.1 | 0/3 | 0.0 | 11.4 |  |
| w80-s60 | 14/21 | 13.9 | 38.9 | 58.3 | 66.7 | 86.1 | 0.363 | 50.0 (n=3) | 50.0 | 0/3 | 0.0 | 12.5 | +1 ins-014 / -0  |
| w120-s60 | 13/21 | 19.4 | 47.2 | 61.1 | 66.7 | 88.0 | 0.405 | 61.1 (n=3) | 44.4 | 0/3 | 0.0 | 204.8 | +0  / -0  |
| w256-s192 | 12/21 | 19.4 | 41.7 | 61.1 | 72.2 | 82.4 | 0.393 | 77.8 (n=3) | 77.8 | 0/3 | 0.0 | 70.5 | +0  / -1 ins-006 |
| w320-s240 | 13/21 | 19.4 | 47.2 | 66.7 | 77.8 | 81.5 | 0.430 | 72.2 (n=3) | 55.6 | 0/3 | 0.0 | 55.0 | +1 ins-015 / -1 ins-013 |
| w160-s80 | 13/21 | 16.7 | 47.2 | 61.1 | 66.7 | 90.7 | 0.421 | 77.8 (n=3) | 61.1 | 0/3 | 0.0 | 63.9 | +0  / -0  |
| top2 | 15/21 | 16.7 | 50.0 | 66.7 | 66.7 | 85.2 | 0.400 | 61.1 (n=3) | 44.4 | 0/3 | 0.0 | 70.1 | +2 ins-014 ins-015 / -0  |
| ctx-title | 16/21 | 35.2 | 74.1 | 78.7 | 83.3 | 84.3 | 0.648 | 55.6 (n=3) | 55.6 | 0/3 | 0.0 | 12.6 | +4 ins-014 ins-015 ins-029 ins-032 / -1 ins-025 |
| ctx-title-meta | 13/21 | 40.7 | 64.8 | 69.4 | 88.9 | 86.1 | 0.621 | 66.7 (n=3) | 55.6 | 0/3 | 0.0 | 10.9 | +3 ins-014 ins-015 ins-032 / -3 ins-011 ins-025 ins-035 |

- baseline: `vector+evidence`  — run 20261214T211648Z-vector+evidence-insurance-dev-b9daaa
- w80-s60: `vector(w80-s60)+evidence` {"retriever": {"windows": {"window": 80, "stride": 60}}} — run 20261214T211740Z-vector(w80-s60)+evidence-insurance-dev-61c272
- w120-s60: `vector(w120-s60)+evidence` {"retriever": {"windows": {"window": 120, "stride": 60}}} — run 20261214T212128Z-vector(w120-s60)+evidence-insurance-dev-ef3446
- w256-s192: `vector(w256-s192)+evidence` {"retriever": {"windows": {"window": 256, "stride": 192}}} — run 20261214T212513Z-vector(w256-s192)+evidence-insurance-dev-634c3c
- w320-s240: `vector(w320-s240)+evidence` {"retriever": {"windows": {"window": 320, "stride": 240}}} — run 20261214T212624Z-vector(w320-s240)+evidence-insurance-dev-f7389e
- w160-s80: `vector(w160-s80)+evidence` {"retriever": {"windows": {"window": 160, "stride": 80}}} — run 20261214T212752Z-vector(w160-s80)+evidence-insurance-dev-727c5a
- top2: `vector(top2)+evidence` {"retriever": {"aggregate": "top2"}} — run 20261214T212756Z-vector(top2)+evidence-insurance-dev-561a09
- ctx-title: `vector(ctx-title)+evidence` {"retriever": {"windows": {"context": "title"}}} — run 20261214T212951Z-vector(ctx-title)+evidence-insurance-dev-b5f8be
- ctx-title-meta: `vector(ctx-title-meta)+evidence` {"retriever": {"windows": {"context": "title+meta"}}} — run 20261214T213100Z-vector(ctx-title-meta)+evidence-insurance-dev-fe4b55
