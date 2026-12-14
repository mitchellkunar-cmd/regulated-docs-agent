## chunking — fda_manufacturing (dev)

| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | false ans | unsupported | retrieve p50 ms | vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 26/34 | 63.8 | 79.3 | 86.2 | 93.1 | 91.4 | 0.840 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 6.3 |  |
| w80-s60 | 26/34 | 65.5 | 86.2 | 86.2 | 93.1 | 94.8 | 0.854 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 8.7 | +0  / -0  |
| w120-s60 | 27/34 | 62.1 | 87.9 | 89.7 | 93.1 | 94.8 | 0.849 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 11.8 | +1 fda-046 / -0  |
| w256-s192 | 24/34 | 60.3 | 75.9 | 79.3 | 93.1 | 91.4 | 0.800 | 87.5 (n=4) | 62.5 | 3/5 | 0.0 | 93.8 | +0  / -2 fda-005 fda-056 |
| w320-s240 | 26/34 | 56.9 | 75.9 | 86.2 | 89.7 | 91.4 | 0.791 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 13.6 | +1 fda-039 / -1 fda-005 |
| w160-s80 | 26/34 | 67.2 | 82.8 | 86.2 | 94.8 | 89.7 | 0.850 | 75.0 (n=4) | 75.0 | 3/5 | 0.0 | 83.8 | +1 fda-039 / -1 fda-005 |
| top2 | 26/34 | 56.9 | 82.8 | 87.9 | 93.1 | 94.8 | 0.802 | 87.5 (n=4) | 62.5 | 3/5 | 0.0 | 83.2 | +0  / -0  |
| ctx-title | 28/34 | 75.9 | 84.5 | 87.9 | 98.3 | 94.8 | 0.913 | 87.5 (n=4) | 87.5 | 3/5 | 0.0 | 11.3 | +2 fda-039 fda-046 / -0  |
| ctx-title-meta | 26/34 | 69.0 | 82.8 | 84.5 | 93.1 | 87.9 | 0.871 | 87.5 (n=4) | 75.0 | 3/5 | 0.0 | 11.2 | +1 fda-046 / -1 fda-005 |

- baseline: `vector+evidence`  — run 20261214T204901Z-vector+evidence-fda_manufacturing-dev-46be1a
- w80-s60: `vector(w80-s60)+evidence` {"retriever": {"windows": {"window": 80, "stride": 60}}} — run 20261214T205101Z-vector(w80-s60)+evidence-fda_manufacturing-dev-b5148e
- w120-s60: `vector(w120-s60)+evidence` {"retriever": {"windows": {"window": 120, "stride": 60}}} — run 20261214T205347Z-vector(w120-s60)+evidence-fda_manufacturing-dev-c585cc
- w256-s192: `vector(w256-s192)+evidence` {"retriever": {"windows": {"window": 256, "stride": 192}}} — run 20261214T205656Z-vector(w256-s192)+evidence-fda_manufacturing-dev-3d5898
- w320-s240: `vector(w320-s240)+evidence` {"retriever": {"windows": {"window": 320, "stride": 240}}} — run 20261214T210054Z-vector(w320-s240)+evidence-fda_manufacturing-dev-03a9ae
- w160-s80: `vector(w160-s80)+evidence` {"retriever": {"windows": {"window": 160, "stride": 80}}} — run 20261214T210716Z-vector(w160-s80)+evidence-fda_manufacturing-dev-ca25fd
- top2: `vector(top2)+evidence` {"retriever": {"aggregate": "top2"}} — run 20261214T210726Z-vector(top2)+evidence-fda_manufacturing-dev-d83555
- ctx-title: `vector(ctx-title)+evidence` {"retriever": {"windows": {"context": "title"}}} — run 20261214T211408Z-vector(ctx-title)+evidence-fda_manufacturing-dev-924cc4
- ctx-title-meta: `vector(ctx-title-meta)+evidence` {"retriever": {"windows": {"context": "title+meta"}}} — run 20261214T211646Z-vector(ctx-title-meta)+evidence-fda_manufacturing-dev-61fd78
