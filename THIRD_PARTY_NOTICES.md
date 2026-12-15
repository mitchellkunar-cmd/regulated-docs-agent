# Third-party notices

This project's own code, documentation and the synthetic Commercial Package Policy are under the MIT License ([LICENSE](LICENSE)). The items below are not covered by that license.

## Source documents (corpus/)

- **Code of Federal Regulations** (21 CFR Parts 210 and 211; 44 CFR Parts 59 and 61, including the Standard Flood Insurance Policy forms), 2025 annual edition, from govinfo.gov bulk data. U.S. government works, not subject to copyright in the United States.
- **FDA warning letters** (40 letters), from fda.gov. U.S. government works. They name the companies FDA wrote to, exactly as FDA published them; inclusion here is for research on public enforcement records and implies nothing beyond what each letter states.
- **New York Insurance Law section 3404** and **California Insurance Code section 2071**. Enacted statute text is not subject to copyright (*Georgia v. Public.Resource.Org*, 2020). Corpus v1 holds only the statute text, extracted from the copies at codes.findlaw.com; no FindLaw-authored material is included. Re-sourcing from the official sites (nysenate.gov, leginfo.legislature.ca.gov) is in progress; see [docs/CORPUS_VERSIONS.md](docs/CORPUS_VERSIONS.md).

Each document's source URL and retrieval details are in `corpus/manifest_*.json`.

## Python packages

Installed from PyPI by `pip`, not redistributed here.

| Package | License |
|---|---|
| anthropic | Apache-2.0 |
| httpx | BSD-3-Clause |
| langgraph | MIT |
| pydantic | MIT |
| PyYAML | MIT |
| fastembed (optional `semantic` extra) | Apache-2.0 |
| onnxruntime (via fastembed) | MIT |
| tokenizers, huggingface-hub (via fastembed) | Apache-2.0 |
| numpy | BSD-3-Clause |
| psycopg, psycopg-binary (optional `pg` extra) | LGPL-3.0 |
| pgvector (optional `pg` extra) | MIT |
| pytest, ruff (optional `dev` extra) | MIT |

## Models

Downloaded at run time into a local cache by the optional `semantic` extra; none are committed.

| Model | License |
|---|---|
| BAAI/bge-small-en-v1.5 (ONNX build published by Qdrant) | MIT |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | Apache-2.0 |
| Xenova/ms-marco-MiniLM-L-6-v2 (ONNX conversion) | **no license stated** by its publisher (no tag, card license or license file); converted from the Apache-2.0 model above. Used only by the rejected `hybrid-rerank` system, which is not supported and loads it only with `RDA_ALLOW_UNVERIFIED_MODEL_LICENSES=1` |
| cross-encoder/nli-deberta-v3-small | Apache-2.0 |
| jinaai/jina-reranker-v1-turbo-en | Apache-2.0 |

Hosted models (Claude Haiku 5.5, Claude Sonnet 5.5) are used through the Anthropic API under Anthropic's terms. Their recorded outputs in `results/` are kept as evaluation evidence.
