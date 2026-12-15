"""Freeze the two configurations carried into independent validation, and check them later.

    python scripts/freeze_candidates.py --write        # once; refuses to overwrite
    python scripts/freeze_candidates.py --check        # answerer, prompts and options, from code (no models)
    python scripts/freeze_candidates.py --check --full # also the retriever (needs the semantic extra)

A is the default (the E15 grounded answerer). E is the experimental candidate (batched semantic
verification with signals, one repair call per rejected claim, the second-pass sufficiency judge and
one follow-up search). Each is written to evals/candidates/<name>.json with:

- the system name and options exactly as scripts/pipeline_compare.py ran them, less the per-run
  spending cap and spend file;
- the answerer's behavior config built from the current code, and its SHA-256 (prompt hashes,
  model, effort, timeouts, call limits, verification and second-pass settings);
- the retriever's behavior config as recorded in the phase 4 run, less per-run timings;
- the scorer version and the phase 4 runs that are the evidence for the decision.

`--check` rebuilds each configuration from code and fails on any difference, so a changed prompt,
model setting or retrieval parameter cannot slip into a validation run unnoticed. Changing a
candidate after freezing means a new candidate with a new name, not an edit.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pipeline_compare as pc  # noqa: E402

from rdagent.evals.scoring import SCORER_VERSION  # noqa: E402

OUT = ROOT / "evals" / "candidates"
LEDGER = ROOT / "results" / "bench" / "pipeline_compare" / "phase4.json"
FROZEN = ROOT / "results" / "frozen" / "2026-12-15-phase4"
DOMAIN = "fda_manufacturing"  # the behavior config is the same for both domains except passage counts
ROLES = {"A": "default", "E": "experimental candidate for independent validation (not the default)"}
# Values that differ between runs of the same configuration and say nothing about its behavior.
VOLATILE = {"spend_cap_usd", "spend_file", "embed_seconds", "embedded_now"}


def strip(obj):
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def candidate_options(name: str) -> dict:
    o = copy.deepcopy(pc.options(name, 0.0))
    o["provider_options"] = {k: v for k, v in o["provider_options"].items() if k not in VOLATILE}
    return o


def answerer_config(name: str) -> dict:
    """The answerer built from code without the retriever, so no embedding model is needed."""
    from rdagent.answer.grounded import build_grounded
    from rdagent.answer.references import ReferenceResolver
    from rdagent.metadata import load_metadata
    from rdagent.systems import _structured, _titles

    o = candidate_options(name)
    o.pop("retriever")
    structured, config = _structured(DOMAIN)
    resolver = ReferenceResolver(structured.passages, config, _titles(DOMAIN))
    return strip(build_grounded(resolver, structured.by_id, documents=load_metadata(DOMAIN), **o).config())


def retriever_config_from_code(name: str) -> dict:
    from rdagent.systems import build_system

    return strip(build_system(f"{pc.BASE}", DOMAIN, candidate_options(name)).config()["retriever"])


def recorded(name: str) -> tuple[dict, list[str]]:
    """The phase 4 runs of this configuration, and the recorded config of its first live dev run."""
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    runs = [e["run"] for e in ledger if e["config"] == name and e["mode"] in ("live", "replay")]
    live = [r for r in runs if f"[{name}]-{DOMAIN}-dev" in r]
    cfg = json.loads((FROZEN / live[0] / "run.json").read_text(encoding="utf-8"))["system"]["config"]
    return strip(cfg), runs


def build(name: str) -> dict:
    rec, runs = recorded(name)
    answerer = answerer_config(name)
    if answerer != rec["answerer"]:
        diff = {k for k in answerer.keys() | rec["answerer"].keys() if answerer.get(k) != rec["answerer"].get(k)}
        sys.exit(f"{name}: the code's answerer differs from the recorded phase 4 run in {sorted(diff)}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    return {"candidate": name, "role": ROLES[name], "system": pc.BASE, "options": candidate_options(name),
            "answerer": answerer, "answerer_sha256": sha(answerer),
            "retriever": rec["retriever"], "retriever_sha256": sha(rec["retriever"]),
            "scorer": SCORER_VERSION, "frozen_at_commit": commit,
            "evidence_runs": runs, "evidence_archive": str(FROZEN.relative_to(ROOT)).replace("\\", "/"),
            "note": "Frozen in phase 5. Validation runs must use exactly this configuration; a change is a new "
                    "candidate. Spending caps are set per run and are not part of the behavior config."}


def write() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ROLES:
        path = OUT / f"{name}.json"
        if path.exists():
            sys.exit(f"{path} exists; a frozen candidate is never overwritten")
        path.write_text(json.dumps(build(name), indent=1) + "\n", encoding="utf-8")
        print(f"froze {name} -> {path.relative_to(ROOT)}")
    return 0


def check(full: bool) -> int:
    bad = 0
    for name in ROLES:
        frozen = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
        checks = {"options": (candidate_options(name), frozen["options"]),
                  "answerer": (sha(answerer_config(name)), frozen["answerer_sha256"]),
                  "scorer": (SCORER_VERSION, frozen["scorer"])}
        if full:
            checks["retriever"] = (sha(retriever_config_from_code(name)), frozen["retriever_sha256"])
        for what, (now, then) in checks.items():
            if now != then:
                bad += 1
                print(f"CHANGED {name} {what}")
        missing = [r for r in frozen["evidence_runs"] if not (ROOT / frozen["evidence_archive"] / r).is_dir()]
        if missing:
            bad += 1
            print(f"MISSING {name}: {len(missing)} evidence runs not in the archive")
    print(f"{len(ROLES)} candidates checked ({'full' if full else 'answerer, options, scorer'}), {bad} problem(s)")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--full", action="store_true", help="also rebuild the retriever (needs embeddings)")
    args = ap.parse_args(argv)
    return write() if args.write else check(args.full)


if __name__ == "__main__":
    raise SystemExit(main())
