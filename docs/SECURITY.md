# Security architecture, its limits, and benchmark leakage

## Security architecture and its limits

What is built:

- **Retrieved text is untrusted.** Passages are wrapped and labeled as data, never as instructions. Adversarial cases put instructions in the question; the grounded answerer ignored them in the recorded runs. A separate probe plants instructions in every retrieved passage (`scripts/adversarial.py --inject`).
- **Claims are checked in code**, so a model can't cite a passage that wasn't retrieved or quote text that isn't there.
- **Execution is bounded:** call budget, timeouts, retries, and a persistent spending cap that reserves each call's worst case before sending it.
- **Credentials** are read at call time from the environment or a file outside the repository. They are never logged, never written to traces, and hidden from object representations. CI runs with no key and makes no paid calls.
- **The demo app** binds to loopback, refuses live mode on any other address, is read-only off loopback, caps live spending at $2, sends a strict Content-Security-Policy, renders all data as text, and never serves prompts or model reasoning.
- **Models with unverified licenses are never loaded by default.** The rejected reranker's ONNX mirror states no license, so it loads only with `RDA_ALLOW_UNVERIFIED_MODEL_LICENSES=1`, and CI never loads it.
- **The optional database** enforces tenants and access groups with PostgreSQL row-level security and keeps an audit trail.
- **Before publication**, files and the full Git history were scanned for secrets and personal data ([docs/PUBLICATION_AUDIT.md](PUBLICATION_AUDIT.md)).

Limits:

- Resistance to prompt injection was observed on a handful of adversarial cases, not proven. A model can still be manipulated in ways those cases don't cover.
- The lexical check confirms that a quote exists, not that the claim follows from it. Semantic verification (E) is itself a model judgment.
- The demo app has no authentication and no rate limiting beyond live mode's cap. It is not meant to be exposed to a network.
- No external security review, penetration test or threat model has been done.

## Leakage findings

Measured in [docs/LEAKAGE.md](LEAKAGE.md), with no model calls:

- **Repeated observation:** the test split has been scored in 30 recorded runs and read case by case.
- **Shared passages:** 18 of 30 answerable FDA test questions and 14 of 19 insurance ones share a gold passage with a dev question; 25 of 30 and 19 of 19 rest on documents dev also covers.
- **Same author:** one person wrote the dev, test and adversarial questions.
- **Near duplicates:** a few test questions closely paraphrase dev questions.

So dev is a tuning set, test is a historical regression benchmark, and only a new, independently written set can validate anything.
