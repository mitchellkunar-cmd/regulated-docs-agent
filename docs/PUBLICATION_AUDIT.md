# Publication readiness audit (v0.4.0 release candidate)

Date: 2026-12-15. Scope: every tracked file on branch `retrieval-architecture` and every patch on every branch and tag (56 commits). Nothing here has been pushed; the audit is the basis for that decision.

## Summary

| Area | Result | Action before publishing |
|---|---|---|
| Secrets (files and full history) | 0 found | none |
| Personal data | 0 non-public findings; 121 public-record findings, all quoted from public FDA warning letters | none |
| Commit identity | one author, GitHub no-reply address | none |
| Document redistribution | CFR and FDA warning letters: U.S. government works. Two state statutes copied from FindLaw | **recommended:** re-source the two statutes from the official state sites (see below) |
| Dependency licenses | all permissive except psycopg (LGPL-3.0, optional extra, not redistributed) | none |
| Model licenses | MIT or Apache-2.0 upstream; one ONNX mirror's card states no license | none required (models are downloaded at run time, not redistributed); noted in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) |
| Repository size | 569 tracked files, 22.0 MB uncompressed; Git objects 5.8 MB | none |
| Generated artifacts and caches | `.cache/`, `results/runs/`, `.venv/`, model files ignored; only frozen evidence archives tracked | none |
| Environment-specific paths | 0 home-directory paths in files or history | none |
| Eval records | contain questions written for this project, public document text and model outputs; no user data, no credentials | none |
| Install reproducibility | fresh clone: lint, 275 tests, integrity checks pass with no network and no paid calls | see "Reproducibility" |

**Recommendation:** ready to publish once the owner approves a push. The FindLaw re-sourcing is recommended, not blocking; it is listed as a known issue in the release notes if it is not done first.

## Secrets and personal data

Tool: [scripts/publication_scan.py](../scripts/publication_scan.py), run as `python scripts/publication_scan.py --history`. It checks tracked and untracked files and every patch in `git log --all`. Patterns: Anthropic, OpenAI, AWS, GitHub, Google, Slack and Hugging Face key formats, private-key headers, JWTs, `key = "value"` assignments, credentials in URLs, email addresses, phone numbers and Windows or Unix home-directory paths. Output is masked, so it is safe to keep.

Result:

| Where | Kind | Count | Status |
|---|---|---|---|
| files | secret | 0 | |
| history | secret | 0 | |
| files and history | home-directory path | 0 | |
| files | email | 108 | public record: FDA contact addresses quoted from warning letters |
| history | email | 11 | public record, same addresses |
| files and history | phone | 1 each | public record, from a warning letter |

Additional string checks over the full history found no personal Gmail address, no local user name, no credential-file name and no client or employer name. `.env.example` contains `ANTHROPIC_API_KEY=` with no value. The API key is read from a file outside the repository at call time (`ANTHROPIC_API_KEY_FILE`) and is never logged. This audit found one gap and fixed it: the model configuration object would have shown the key in its `repr()` if anything printed it. The key field is now excluded from `repr()`, and [tests/test_key_handling.py](../tests/test_key_handling.py) checks that, plus that no recorded run in `results/frozen/` contains a key.

The scanner is a pattern scan. A dedicated scanner (gitleaks or GitHub secret scanning) should also be enabled once the repository is public.

## Document redistribution

| Collection | Documents | Source | Status |
|---|---|---|---|
| FDA manufacturing | 21 CFR Parts 210 and 211 | govinfo.gov bulk data | U.S. government work, public domain |
| | 40 FDA warning letters | fda.gov | U.S. government works, public domain. They name companies, as published by FDA |
| Insurance | 44 CFR Parts 59 and 61, three Standard Flood Insurance Policy forms | govinfo.gov bulk data | public domain |
| | New York Insurance Law section 3404 | codes.findlaw.com | statute text is not copyrightable; the copy came from a commercial site whose terms restrict reuse |
| | California Insurance Code section 2071 | codes.findlaw.com | same |
| | Commercial Package Policy | written for this project, marked SYNTHETIC | MIT, with the code |

Recommendation for the two statutes: replace the FindLaw copies with text from nysenate.gov (New York) and leginfo.legislature.ca.gov (California), rebuild the passages and record the change. This changes passage hashes, so it must be done as its own versioned corpus change, and the frozen runs stay as they are (they record the hashes they used). It is not done in this release because it is a corpus change, and this phase freezes the corpus.

## Licenses

### Python dependencies

| Package | Use | License |
|---|---|---|
| anthropic | model calls (optional at run time) | Apache-2.0 |
| httpx | HTTP | BSD-3-Clause |
| langgraph | pipeline graph | MIT |
| pydantic | data models | MIT |
| PyYAML | config | MIT |
| fastembed, onnxruntime, tokenizers, huggingface-hub, numpy | `semantic` extra: embeddings, reranking, NLI | Apache-2.0 / MIT / Apache-2.0 / Apache-2.0 / BSD-3-Clause |
| psycopg, psycopg-binary | `pg` extra | LGPL-3.0 (used unmodified as a library; not redistributed) |
| pgvector | `pg` extra | MIT |
| pytest, ruff | `dev` extra | MIT |

### Models (downloaded at run time to a local cache, never committed)

| Model | Use | License |
|---|---|---|
| BAAI/bge-small-en-v1.5 (Qdrant ONNX build) | embeddings | MIT |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | reranking experiments | Apache-2.0 |
| Xenova/ms-marco-MiniLM-L-6-v2 (ONNX mirror) | reranking experiments | card states none; upstream Apache-2.0 |
| cross-encoder/nli-deberta-v3-small | local NLI verifier experiments | Apache-2.0 |
| jinaai/jina-reranker-v1-turbo-en | reranking experiment | Apache-2.0 |
| Claude Haiku 5.5, Claude Sonnet 5.5 | hosted API, configurations A and E | Anthropic commercial terms; outputs recorded in this repository |

SPLADE was not downloaded and is not used.

## Size and generated artifacts

- Tracked: 569 files, 22.0 MB uncompressed. The largest are the passage files (1.0 MB and 0.4 MB) and the frozen run archives.
- `results/frozen/2026-12-15/` (18 runs) and `results/frozen/2026-12-15-phase4/` (60 runs) are tracked on purpose: they are the evidence behind every reported number, with hashes checked by `scripts/freeze_baseline.py --check`.
- Ignored: `.cache/` (models, spend ledgers, response cache), `results/runs/` (scratch runs), `.venv/`, `__pycache__/`.
- No model binaries, databases, notebooks or archives are tracked.

## Eval records

Records hold the question, the retrieved passages (public document text), the model's answer and claims, scores and timings. Traces also hold the model's raw output; the demo app never serves it. No record holds a prompt template with secrets, an API key, a request header, a local path or a person's data beyond what FDA published. The spend ledgers that hold per-call costs are under `.cache/` and are not tracked.

## Reproducibility

Checked on a fresh local clone, using the existing virtual environment because installing packages needs a download:

| Step | Result |
|---|---|
| `ruff check .` | clean |
| `pytest -q` | 278 passed (DB tests skip without PostgreSQL) |
| `python -m rdagent.evals verify` | OK |
| `scripts/freeze_baseline.py --check` (both archives) | 18 of 18 and 60 of 60 unchanged |
| `scripts/freeze_candidates.py --check --full` | 0 problems |
| `scripts/publication_scan.py --history` | 0 failing findings |
| demo app, local mode | serves every page with no key and no network |

A first install from PyPI (`pip install -e ".[dev,semantic]"`) was not repeated here, because it needs downloads. CI does it on every run.

## History

No history rewrite is needed: nothing sensitive was ever committed. The experiment history is kept as is.
