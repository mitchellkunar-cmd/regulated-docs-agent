"""Freeze a baseline: copy the reported runs' records into a committed archive, with a manifest.

    python scripts/freeze_baseline.py --name 2026-12-15 [--check]

results/runs/ is gitignored, so without this the question-level records behind the reported numbers
would live on one laptop. For each run in scripts/reconcile.py's RUNS, this copies run.json,
summary.json, cases.jsonl and traces.jsonl to results/frozen/<name>/<run_id>/ and writes
results/frozen/<name>/MANIFEST.json: the git commit, the scorer version, each run's config hash,
prompt hash, eval-set hash and the SHA-256 of every copied file. `--check` re-hashes an existing
archive against its manifest and fails on any difference. An existing archive is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reconcile import RUNS, RUNS_DIR

from rdagent.evals.scoring import SCORER_VERSION

ROOT = Path(__file__).resolve().parents[1]
FILES = ("run.json", "summary.json", "cases.jsonl", "traces.jsonl")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ledger_runs(path: Path) -> list[tuple[str, str]]:
    """(label, run id) for every run in a comparison ledger (scripts/pipeline_compare.py) or in a
    report with a "runs" list of run ids (scripts/oracle_evidence.py)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return [(path.stem, r) for r in data["runs"]]
    return [(f"{e['config']} {e['mode']} rep{e['repeat']}", e["run"]) for e in data]


def freeze(name: str, run_list: list[tuple[str, str]] | None = None, note: str | None = None) -> int:
    dest = ROOT / "results" / "frozen" / name
    if dest.exists():
        sys.exit(f"{dest} exists; a frozen baseline is never overwritten")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT, check=True).stdout.strip()
    runs = []
    for exp, run_id in run_list or RUNS:
        src = RUNS_DIR / run_id
        out = dest / run_id
        out.mkdir(parents=True)
        files = {}
        for f in FILES:
            shutil.copy2(src / f, out / f)
            files[f] = sha(out / f)
        run = json.loads((src / "run.json").read_text(encoding="utf-8"))
        answerer = run["system"]["config"].get("answerer", {})
        runs.append({"experiment": exp, "run_id": run_id, "system": run["system"]["name"],
                     "split": run["eval_set"]["split"], "domain": run["eval_set"]["domain"],
                     "run_commit": run["git"]["commit"], "run_tree_dirty": run["git"]["dirty"],
                     "system_config_sha256": run["system"]["config_sha256"],
                     "prompt_sha256": answerer.get("prompt_sha256"), "model": answerer.get("model"),
                     "eval_set_sha256": run["eval_set"]["sha256"], "files": files})
    manifest = {"name": name, "frozen_at_commit": commit, "scorer": SCORER_VERSION,
                "note": note or ("Baseline frozen before the P1-P3 work (evidence sufficiency, semantic "
                                 "verification, scorer v2). The test split is a historical regression benchmark, "
                                 "not independent validation (docs/LEAKAGE.md)."), "runs": runs}
    (dest / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"froze {len(runs)} runs to {dest}")
    return 0


def check(name: str) -> int:
    dest = ROOT / "results" / "frozen" / name
    manifest = json.loads((dest / "MANIFEST.json").read_text(encoding="utf-8"))
    bad = 0
    for r in manifest["runs"]:
        for f, digest in r["files"].items():
            if sha(dest / r["run_id"] / f) != digest:
                print(f"CHANGED {r['run_id']}/{f}")
                bad += 1
    print(f"{len(manifest['runs'])} runs checked, {bad} changed files")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--runs-from", type=Path, nargs="*", help="freeze the runs named in these ledgers instead")
    ap.add_argument("--note")
    args = ap.parse_args()
    if args.check:
        return check(args.name)
    runs = [r for p in args.runs_from for r in ledger_runs(p)] if args.runs_from else None
    return freeze(args.name, runs, args.note)


if __name__ == "__main__":
    sys.exit(main())
