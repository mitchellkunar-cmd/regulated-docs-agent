# Publication readiness audit (v0.4.0, release candidate 4)

Date: 2026-12-15. Scope: every tracked file on branch `retrieval-architecture`, and every patch on every branch and tag in the local repository, including `origin/main` and tags v0.1.0 to v0.3.0, which are already public.

**Repository status.** `github.com/mitchellkunar-cmd/regulated-docs-agent` already exists and is **public**. `main` (v0.3.0) and tags v0.1.0 to v0.3.0 were pushed on 2026-12-11 and 2026-12-12, and CI passed on them. The v0.4 work (branch `retrieval-architecture`) has not been pushed to it. It is verified first in a separate private repository (`regulated-docs-agent-staging`), and pushed to the public repository only after the owner approves the staging results.

## Summary

| Area | Result | Open action |
|---|---|---|
| Secrets, files and full history | 0 (project scanner); GitHub secret scanning and push protection enabled on the repository, 0 alerts; Gitleaks over all refs: 25 findings, all reviewed false positives (cache keys, see below) | none |
| Personal data | 0 non-public; 121 public-record findings, quoted from FDA warning letters | none |
| Client and employer information | no client, employer or engagement named in any file or commit. The old README statement that the project began from a client requirement (public on `main` since commit 33e3582) names no one; it is replaced on this branch | none, unless the owner wants it removed from history (needs a rewrite and force-push; not recommended) |
| Commit identity | one author, GitHub no-reply address | none |
| Third-party documents | CFR and FDA letters: U.S. government works. NY §3404 and CA §2071: statute text only, no FindLaw-authored material committed | official re-sourcing awaits copies saved from the state sites (see below) |
| Dependency licenses | permissive, except psycopg (LGPL-3.0, optional extra, used unmodified, not redistributed) | none |
| Model licenses | every supported model is MIT or Apache-2.0. The rejected reranker's ONNX mirror states no license, so it is removed from every supported path and from CI | none |
| Vulnerabilities | pip-audit in CI over all extras: 86 packages, 0 known vulnerabilities (pytest resolved to 9.2.0). Locally, pytest 8.4.2 is affected by CVE-2025-71176, so the constraint is raised to ≥ 9.0.3; local pip 25.0.1 is a tool, not a dependency | none |
| Repository size | about 590 tracked files, about 22 MB uncompressed; no binaries, models, databases or caches | none |
| Frozen model outputs | public document text, questions, answers, scores; no credentials or personal data | none |
| Screenshots | demo content only; the prototype disclaimer is visible on every page | none |
| Repository configuration | `.env` and caches ignored; `.env.example` has placeholders only; the database port is bound to 127.0.0.1; the workflow has read-only permissions and no secrets | none |
| Demo | loopback by default; live mode refused off loopback; read-only off loopback; described as a local tool, never as a network service | none |
| Install and CI | CI runs on every branch, with a clean PyPI install, a wheel build and security jobs. The first runs in private staging found two CI problems, both fixed in rc.3: a plain `pytest` could not import shared test fixtures, and a fresh install resolved a newer fastembed than the frozen candidates record | none |

**Recommendation:** ready to publish as a research prototype once rc.4 passes CI in the private staging repository and the owner approves. The one open item, official statute provenance, does not block publication; it is described below.

## Secrets and personal data

**Project scanner.** [scripts/publication_scan.py](../scripts/publication_scan.py), run as `--history`. It covers tracked and untracked files plus every patch in `git log --all`. It looks for key formats (Anthropic, OpenAI, AWS, GitHub, Google, Slack, Hugging Face), private keys, JWTs, `key = "value"` assignments, credentials in URLs, email addresses, phone numbers and home-directory paths. Output is masked.

| Where | Kind | Count | Status |
|---|---|---|---|
| files and history | secret | 0 | |
| files and history | home-directory path | 0 | |
| files | email | 108 | public record: FDA contact addresses quoted from warning letters |
| history | email | 11 | public record, same addresses |
| files and history | phone | 1 each | public record, from a warning letter |

**String checks over every revision of every file in all refs** for the owner's employer, past client names, local user names, personal email, credential-file names and test-environment host names: 0 occurrences. The owner's name appears only in `LICENSE` (copyright) and the GitHub username in URLs.

**Established tools.**

- GitHub secret scanning and push protection are enabled on the repository, with 0 alerts.
- Gitleaks (v8.18.4, every commit on every ref, values redacted) runs in CI's `security` job. It is not installed locally.
- Its first run (rc.2, private staging) reported 25 `generic-api-key` findings, all in `results/bench/query_rewrites.jsonl` (commits a80d260 and 301bdf5). Each is that file's `key` field: a 20-character hex cache key computed as SHA-256 of model, prompt hash and question (`QueryRewriter.key` in `src/rdagent/systems/query_expansion.py`). They are not credentials. The 25 exact findings are listed in `.gitleaksignore`, with the reason; any other finding is still reported. The job stays informational, so its report is read on every release rather than trusted from a green status.

**Credentials.** The API key is read at call time from the environment or from a file outside the repository, and is never logged. In the previous phase the key field was excluded from the configuration object's `repr()`; tests check that, and that no frozen record contains a key.

## Client and employer information

- No file or commit names a client, employer or engagement.
- The README's opening statement is replaced with: "This independently developed research prototype explores the challenges of building reliable, auditable AI systems for regulated document environments, including pharmaceutical manufacturing and insurance."
- Narrative uses of "the client" in the documentation and the domain files are reworded as an illustrative scenario. The domain description text is not read by any code or prompt, so no recorded hash changes.
- Two places keep the old wording on purpose:
  - Comments in the hash-locked eval sets (`evals/*.yaml`) say "the client's quality team" and "No client documents are in the corpus." Editing them would change the eval-set hashes recorded by every run. They name no one.
  - Released notes from v0.3.0 keep "a client's own vocabulary", describing a hypothetical deployment.
- The old client-origin statement is in the public history on `main`. It names no client. Removing it would need a history rewrite and a force-push of a public repository, which this audit does not recommend and which needs the owner's explicit approval.

## Third-party documents

| Collection | Documents | Source | Status |
|---|---|---|---|
| FDA manufacturing | 21 CFR Parts 210 and 211 | govinfo.gov bulk data | U.S. government work |
| | 40 FDA warning letters | fda.gov | U.S. government works; they name companies, as published by FDA |
| Insurance | 44 CFR Parts 59 and 61, three flood policy forms | govinfo.gov bulk data | U.S. government work |
| | N.Y. Insurance Law §3404, Cal. Insurance Code §2071 | text extracted from codes.findlaw.com | enacted statute text, not copyrightable (*Georgia v. Public.Resource.Org*, 2020) |
| | Commercial package policy | written for this project, labeled synthetic | MIT |

**Statutes: what was checked.**

- Only extracted statute text was ever committed. FindLaw's pages were saved under `corpus/raw/`, which is gitignored and absent from every revision.
- The committed passages contain no FindLaw-authored material: no name, notice, copyright line or annotation.
- The frozen runs quote the same statute text.
- No history rewrite is required for redistribution. This is the project's reading, not legal advice.

**Statutes: official re-sourcing.**

- Both state sites (nysenate.gov, leginfo.legislature.ca.gov) answered automated requests on 2026-12-15 with a Cloudflare bot check. The New York Senate API requires a registered key.
- Bot checks are not circumvented. California's official bulk archive (downloads.leginfo.legislature.ca.gov) is open to scripts, but is 128 MB to 1.2 GB.
- [scripts/resource_statutes.py](../scripts/resource_statutes.py) compares official copies saved in a browser against the corpus v1 text, after checking the v1 hash. It records provenance without changing the corpus. Against the FindLaw pages it reports both statutes identical, which is its self-check.
- The versioning rules are in [CORPUS_VERSIONS.md](CORPUS_VERSIONS.md): identical text changes only the recorded source; different text becomes corpus v2, and all historical results stay labeled v1.

## Licenses

### Python dependencies

| Package | Use | License |
|---|---|---|
| anthropic | model calls (optional at run time) | Apache-2.0 |
| httpx | HTTP | BSD-3-Clause |
| langgraph | pipeline graph | MIT |
| numpy | retrieval arrays (core) | BSD-3-Clause |
| pydantic | data models | MIT |
| PyYAML | config | MIT |
| fastembed, onnxruntime, tokenizers, huggingface-hub | `semantic` extra | Apache-2.0 / MIT / Apache-2.0 / Apache-2.0 |
| psycopg, psycopg-binary | `pg` extra | LGPL-3.0 (used unmodified as a library; not redistributed) |
| pgvector | `pg` extra | MIT |
| pytest, ruff | `dev` extra | MIT |

### Models (downloaded at run time, never committed)

Licenses come from the Hugging Face model metadata, checked on 2026-12-15.

| Model | Use | License | Supported |
|---|---|---|---|
| Qdrant/bge-small-en-v1.5-onnx-Q (BAAI bge-small-en-v1.5) | embeddings (A, E) | MIT | yes |
| cross-encoder/nli-deberta-v3-small | local NLI verifier (experiments) | Apache-2.0 | optional |
| Xenova/ms-marco-MiniLM-L-6-v2 | `hybrid-rerank` (rejected) | **none stated**: no license tag, no card license, no license file; the card says it is an ONNX conversion of the Apache-2.0 `cross-encoder/ms-marco-MiniLM-L-6-v2` | **no**: loads only with `RDA_ALLOW_UNVERIFIED_MODEL_LICENSES=1`; not run in CI |
| jinaai/jina-reranker-v1-turbo-en | one rejected comparison | Apache-2.0 | no (experiment script) |
| Claude Haiku 5.5, Claude Sonnet 5.5 | hosted API | Anthropic commercial terms | A and E use Haiku |

Remaining uncertainty: whether the Xenova conversion carries the upstream Apache-2.0 terms. The project doesn't redistribute it and no supported path downloads it. SPLADE was not downloaded.

## Vulnerabilities

Every package installed in the development environment (70) was checked against the OSV database on 2026-12-15:

| Package | Version | Advisories | Disposition |
|---|---|---|---|
| pytest | 8.4.2 | CVE-2025-71176 (tmpdir handling), fixed in 9.0.3 | dev-only. The constraint was `>=8,<9`, which excluded the fix; it is now `>=9.0.3,<10`. Verified by CI's clean install (the local environment still has 8.4.2, because upgrading needs a download) |
| pip | 25.0.1 | six advisories (CVE-2025-8869, CVE-2026-1703, -3219, -6357, -8643, -13346), fixed by 26.2 | the local installer, not a project dependency; CI upgrades pip before installing |
| others (68) | | none | |

CI's `security` job also runs pip-audit over the resolved environment of all extras (`.[dev,semantic,pg]`). Its first run (rc.2, private staging) audited 86 packages and found 0 known vulnerabilities; pytest resolved to 9.2.0 and pip to 26.3.1. The project itself is skipped as an editable install. Since rc.3 the job also audits the pinned embedding stack of the frozen candidates (`constraints/frozen-candidates.txt`), which CI's test job installs; fastembed 0.9.1 had no advisories in the local OSV check. The reports are read on every release, rather than trusted from the job's green status.

## Size, artifacts and eval records

- About 590 tracked files, about 22 MB uncompressed. The largest are the passage files and the frozen run archives.
- The frozen run archives (18 and 60 runs) are tracked on purpose, as the evidence for every number, and are checked by hash in CI.
- Ignored: `.cache/` (models, spend ledgers, response cache), `results/runs/`, `corpus/raw/`, `.venv/`, `.env`.
- No model binaries, databases, notebooks, archives, keys or certificates are tracked.
- Records hold questions, public document text, model answers and claims, scores and timings. Traces also hold the model's raw output, which the demo never serves. There are no prompts with secrets, keys, request headers, local paths or personal data beyond what FDA published.

## Install and CI

**Local checks:**

| Check | Result |
|---|---|
| full install (`.[dev,semantic]`): `ruff`, `pytest` and `python -m pytest` | clean; 285 passed each way |
| base install only (semantic packages blocked) | 279 passed, 6 skipped (model-dependent tests skip) |
| `evals verify`, `evals audit` | OK; 314 ledger entries intact |
| frozen archives | 18 of 18 and 60 of 60 unchanged |
| frozen candidates (`--check --full`) | 0 problems |
| demo app, recorded mode | serves every page with no key and no network |

**CI** (`.github/workflows/ci.yml`) now runs on a push to any branch or `v*` tag, on pull requests to main, and by hand. Before this release it ran only on `main`, so pushing the release branch would not have run it. Its jobs:

- `test`: lint; tests; eval-set and ledger verification; both frozen archives; the candidates (fast and with the retriever rebuilt); the full-history project scan; the app's JavaScript; an app smoke test; keyword and semantic regression gates on the dev split (no `hybrid-rerank`).
- `install`: a new environment with no pip cache installs the base package from PyPI and runs lint and tests. It then builds the wheel, installs it into a second environment, and checks the version and the app's static files.
- `security`: Gitleaks over all refs (redacted) and pip-audit over all extras, both written to the job summary and kept as artifacts for review.

**First run.** In the private staging repository, rc.2's `install` and `security` jobs passed, and the `test` job failed at `pytest`: six test modules import shared fixtures as `tests.<module>`, which only `python -m pytest` made importable. The same failure reproduced locally with a plain `pytest`, the command the README documents. rc.3 adds the repository root to pytest's `pythonpath`; no test, gate or threshold changed.

**Second run.** With that fixed, every step passed except the full candidate check: rebuilding the retriever on a fresh install resolved fastembed 0.10.0, while A and E were frozen with 0.9.1, and the retriever hash records the embedding library versions. The check was kept unchanged. `constraints/frozen-candidates.txt` pins the frozen stack (fastembed 0.9.1, onnxruntime 1.32.0, numpy 2.5.5), and CI's test job installs with it.

No secret is configured, so no paid call can happen. A clone is the supported installation, because the package reads the corpus, eval sets and frozen results from the repository; the wheel check confirms packaging only.

## History

No history rewrite is required: no secret, personal data or third-party protected material was ever committed. The one item an owner might still want removed, the old client-origin sentence on public `main`, names no one. The experiment history is kept.
