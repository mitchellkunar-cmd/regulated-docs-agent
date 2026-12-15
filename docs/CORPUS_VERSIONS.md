# Corpus versions

Every reported result was measured on **corpus v1**. A later version never rewrites a historical result: runs record the hashes of the passages and eval locks they used, and the frozen archives in `results/frozen/` keep those records.

## v1 (2026-12-11; all results to date)

| Collection | Passages | Sources |
|---|---|---|
| FDA manufacturing | 391 | 21 CFR Parts 210 and 211 (govinfo.gov bulk data, 2025 edition); 40 FDA warning letters (fda.gov) |
| Insurance | 216 | 44 CFR Parts 59 and 61 and the three Standard Flood Insurance Policy forms (govinfo.gov, 2025 edition); New York Insurance Law §3404 and California Insurance Code §2071 (text extracted from FindLaw's copies); a synthetic commercial package policy |

Hashes: `corpus/manifest_*.json` (each source file), `corpus/passages/*.jsonl` (each passage), `evals/*.lock.json` (each gold passage).

### The two state statutes

- **What was committed.** Only the statute text, extracted by `scripts/fetch_corpus.py`. FindLaw's page (navigation, notices, annotations) was saved locally under `corpus/raw/`, which is gitignored; it was never committed. The committed passages were checked for FindLaw-authored material (names, notices, "cite this", copyright lines) and none was found. Section labels such as "Statute" and "First page" come from this project's ingest.
- **Rights.** Enacted statute text is not protected by copyright in the United States (*Georgia v. Public.Resource.Org, Inc.*, 590 U.S. 255 (2020)). FindLaw's terms of use govern access to its website, not the statutes themselves. This is the project's reading, not legal advice.
- **Why re-source.** The official sources are better provenance and avoid any question about how the copy was obtained: nysenate.gov for New York and leginfo.legislature.ca.gov for California.

## Re-sourcing the statutes from the official sites (in progress)

Both official sites return a Cloudflare bot check to scripts, and the New York Senate's API needs a registered key, so the official copies must be saved by a person in a browser. Then:

```bash
python scripts/resource_statutes.py --ny <saved NY 3404 page> --ca <saved CA 2071 page> --retrieved <date> --write
```

The script first checks that the local v1 text still matches the manifest hash. It then finds the statute body in the official page, normalizes quotes, dashes and whitespace, and compares the two word by word. It records the official URL, the retrieval date, the saved file's hash and the result in `corpus/provenance/statutes.json`. As a self-check, it reports both FindLaw pages as identical to v1.

What happens next depends on the result:

- **Identical after normalization:** the official copy becomes the documented source of record for the same text. Passages, locks and results are unchanged, because they don't depend on where identical text came from. The manifest's source URL moves to the official site in a new manifest version, and the v1 provenance (FindLaw URL and hash) stays recorded in `corpus/provenance/statutes.json`.
- **Different:** a **corpus v2** is built with the official text as a separate version, with new passage hashes and new locks. Every eval question citing a changed passage is re-checked. All historical results stay labeled v1. No v2 result is reported until v2 has its own runs, and the historical test split is not rerun.
