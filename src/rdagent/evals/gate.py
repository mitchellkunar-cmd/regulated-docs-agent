"""The regression gate CI runs on every push.

A run passes when:
- no case errored;
- every gated metric meets its floor in evals/gates.yaml; and
- no gated metric dropped more than the allowed tolerance below the promoted baseline for that
  system and domain (evals/baselines/<system>__<domain>.json).

Baselines move only through `promote`, which writes an audit-ledger entry naming the run, so the
bar can't be lowered quietly. Latency and cost are reported but not gated, because they vary by
machine and network; quality metrics on a deterministic system don't.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from rdagent.evals import audit
from rdagent.evals.report import GATED_METRICS

ROOT = Path(__file__).resolve().parents[3]
GATES = ROOT / "evals" / "gates.yaml"
BASELINES = ROOT / "evals" / "baselines"


def baseline_path(system: str, domain: str, root: Path = BASELINES, split: str = "all") -> Path:
    suffix = "" if split == "all" else f"__{split}"
    return root / f"{system}__{domain}{suffix}.json"


def _rule_key(domain: str, split: str) -> str:
    """gates.yaml keys a full-set rule by domain and a split rule by "domain:split"."""
    return domain if split == "all" else f"{domain}:{split}"


def check(run_dir: Path, gates_file: Path = GATES, baselines: Path = BASELINES) -> list[str]:
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    overall = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["overall"]
    system, domain = manifest["system"]["name"], manifest["eval_set"]["domain"]
    split = manifest["eval_set"].get("split", "all")
    gates: dict[str, Any] = yaml.safe_load(gates_file.read_text(encoding="utf-8"))
    rules = gates.get(system, {}).get(_rule_key(domain, split))
    if rules is None:
        return [f"no gate defined for system {system!r} on {_rule_key(domain, split)!r} in {gates_file.name}"]

    problems = []
    if overall["errors"]:
        problems.append(f"{overall['errors']} case(s) raised errors")
    for metric, floor in rules.get("min", {}).items():
        value = overall.get(metric)
        if value is None or value < floor:
            problems.append(f"{metric} is {value}, below the floor of {floor}")

    base_file = baseline_path(system, domain, baselines, split)
    if base_file.exists():
        base = json.loads(base_file.read_text(encoding="utf-8"))
        if base["eval_set_sha256"] != manifest["eval_set"]["sha256"]:
            problems.append("the eval set changed since the baseline was promoted; review the run, then promote it")
        tol = rules.get("max_regression", 0.0)
        for metric in GATED_METRICS:
            old, new = base["overall"].get(metric), overall.get(metric)
            if old is not None and new is not None and new < old - tol:
                problems.append(f"{metric} fell from {old} to {new} (tolerance {tol})")
    else:
        problems.append(f"no baseline at {base_file.name}; promote a reviewed run first")
    return problems


def promote(run_dir: Path, reason: str, ledger: Path, baselines: Path = BASELINES) -> Path:
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    system, domain = manifest["system"]["name"], manifest["eval_set"]["domain"]
    split = manifest["eval_set"].get("split", "all")
    path = baseline_path(system, domain, baselines, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(path.read_text(encoding="utf-8"))["run_id"] if path.exists() else None
    record = {
        "run_id": manifest["run_id"],
        "system": system,
        "domain": domain,
        "split": split,
        "eval_set_sha256": manifest["eval_set"]["sha256"],
        "system_config_sha256": manifest["system"]["config_sha256"],
        "git_commit": manifest["git"]["commit"],
        "overall": summary["overall"],
        "by_category": summary["by_category"],
    }
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    audit.append(ledger, "baseline_promoted", {
        "system": system, "domain": domain, "split": split, "run_id": manifest["run_id"], "replaces": previous,
        "reason": reason, "baseline_sha256": audit.file_digest(path),
    })
    return path
