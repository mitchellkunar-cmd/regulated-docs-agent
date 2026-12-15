"""Intake, sealing and running of an independently written validation (or calibration) set.

    python scripts/validation_set.py check  SET.yaml [SET2.yaml] --provenance PROVENANCE.csv
    python scripts/validation_set.py seal   SET.yaml [...] --provenance P.csv --version v1 --role validation
    python scripts/validation_set.py verify SET.yaml [...] --version v1
    python scripts/validation_set.py run    SET.yaml [...] --version v1 --candidate A --repeats 5 --cap 3.00

The set is written by qualified people who are not the implementation agent (docs/VALIDATION_SPEC.md,
docs/validation/). It is kept outside this repository until the run; only hashes are committed.

- **check** validates every question against the template and the spec. It needs the expected
  outcome and strata; gold passages that exist in the corpus; required facts that appear word for
  word in a gold passage; provenance with an author and a different reviewer, neither the agent; the
  spec's size, decline share and stratum minimums. It also flags a question that duplicates or
  nearly duplicates a development, test or adversarial question (a leakage check).
- **seal** writes evals/validation/seals/<version>.json: file and per-question SHA-256 hashes, the role
  (validation or calibration), and the frozen candidates' hashes. It never writes question text. It
  refuses to overwrite, and it refuses a question already sealed under the other role, so calibration
  and validation data stay separate.
- **verify** refuses a set that changed after sealing.
- **run** verifies the seal and the frozen candidates (scripts/freeze_candidates.py), then runs one
  candidate `--repeats` times with a spending cap. Each run is recorded in the audit ledger, and a
  comparison ledger is written for scripts/validation_analysis.py. It calls a paid model: it needs
  the owner's approval and credentials, and it is never run by CI.

Nothing here writes questions, answers or labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from rdagent.evals.dataset import EvalSet, load_eval_set, normalize
from rdagent.evals.schema import EvalCase
from rdagent.evals.validation import check_seal, intake_problems, seal
from rdagent.ingest import load_passages

SEALS = ROOT / "evals" / "validation" / "seals"
CANDIDATES = ROOT / "evals" / "candidates"
VALIDATION_KEYS = ("expected_outcome", "strata")
ROLES = ("validation", "calibration")
DOMAINS = ("fda_manufacturing", "insurance")
NEAR_DUPLICATE = 0.8  # Jaccard similarity of word sets


def load_set(path: Path) -> tuple[str, list[dict[str, Any]]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return raw.get("domain", ""), [{"domain": raw.get("domain", ""), **c} for c in raw.get("cases", [])]


def load_provenance(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", normalize(text)))


def existing_questions() -> list[tuple[str, str]]:
    out = []
    for domain in DOMAINS:
        for root in (ROOT / "evals", ROOT / "evals" / "adversarial"):
            try:
                out += [(c.id, c.question) for c in load_eval_set(domain, root=root).cases]
            except FileNotFoundError:
                continue
    return out


def case_problems(cases: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    passages: dict[str, Any] = {}
    for d in sorted({c["domain"] for c in cases}):
        if d not in DOMAINS:
            problems.append(f"unknown domain {d!r}; use one of {DOMAINS}")
            continue
        passages.update(load_passages(d))
    known = [(cid, q, _words(q)) for cid, q in existing_questions()]
    for c in cases:
        cid = c.get("id", "?")
        try:
            case = EvalCase.model_validate({k: v for k, v in c.items() if k not in VALIDATION_KEYS})
        except ValueError as e:
            problems.append(f"{cid}: {e}")
            continue
        texts = []
        for cite in case.gold_citations:
            p = passages.get(cite.passage_id)
            if p is None:
                problems.append(f"{cid}: unknown passage {cite.passage_id}")
            else:
                texts.append(normalize(p.text))
        for fact in case.required_facts:
            if texts and not any(normalize(fact) in t for t in texts):
                problems.append(f"{cid}: required fact not word for word in a gold passage: {fact!r}")
        w = _words(case.question)
        for kid, kq, kw in known:
            sim = len(w & kw) / max(1, len(w | kw))
            if normalize(case.question) == normalize(kq) or sim >= NEAR_DUPLICATE:
                problems.append(f"{cid}: duplicates or nearly duplicates development/test question {kid} "
                                f"(similarity {sim:.2f}); validation questions must be new")
    return problems


def gather(paths: list[Path], provenance: Path | None) -> tuple[list[dict[str, Any]], list[str]]:
    cases: list[dict[str, Any]] = []
    for p in paths:
        cases += load_set(p)[1]
    problems = case_problems(cases)
    if provenance is not None:
        problems = intake_problems(cases, load_provenance(provenance)) + problems
    return cases, problems


def cmd_check(args) -> int:
    cases, problems = gather(args.sets, args.provenance)
    for p in problems:
        print("PROBLEM", p)
    print(f"{len(cases)} questions, {len(problems)} problem(s)")
    return 1 if problems else 0


def _seal_path(version: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,40}", version):
        raise SystemExit("version: letters, digits, dot, dash or underscore only")
    return SEALS / f"{version}.json"


def cmd_seal(args) -> int:
    path = _seal_path(args.version)
    if path.exists():
        raise SystemExit(f"{path} exists; a seal is never overwritten")
    cases, problems = gather(args.sets, args.provenance)
    if problems and args.role == "validation":
        raise SystemExit(f"{len(problems)} intake problem(s); run check and fix them before sealing")
    sealed = {"version": args.version, "role": args.role, "sealed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "files": {p.name: seal(p, load_set(p)[1]) for p in args.sets},
              "candidates": {c.stem: json.loads(c.read_text(encoding="utf-8"))["answerer_sha256"]
                             for c in sorted(CANDIDATES.glob("*.json"))},
              "intake_problems": len(problems)}
    mine = {h for f in sealed["files"].values() for h in f["question_sha256"].values()}
    for other in SEALS.glob("*.json"):
        o = json.loads(other.read_text(encoding="utf-8"))
        if o["role"] != args.role:
            theirs = {h for f in o["files"].values() for h in f["question_sha256"].values()}
            if mine & theirs:
                raise SystemExit(f"{len(mine & theirs)} question(s) already sealed as {o['role']} in {other.name}; "
                                 "calibration and validation data must not overlap")
    SEALS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sealed, indent=1) + "\n", encoding="utf-8")
    print(f"sealed {len(cases)} questions as {args.role} {args.version} -> {path}")
    return 0


def cmd_verify(args) -> int:
    sealed = json.loads(_seal_path(args.version).read_text(encoding="utf-8"))
    for p in args.sets:
        if p.name not in sealed["files"]:
            raise SystemExit(f"{p.name} is not part of seal {args.version}")
        check_seal(p, sealed["files"][p.name])
    print(f"{len(args.sets)} file(s) match seal {args.version} ({sealed['role']})")
    return 0


def cmd_run(args) -> int:
    import freeze_candidates

    from rdagent.evals.runner import run_eval
    from rdagent.systems import build_system

    cmd_verify(args)
    sealed = json.loads(_seal_path(args.version).read_text(encoding="utf-8"))
    if sealed["role"] != "validation":
        raise SystemExit("only a validation seal is run as validation")
    if freeze_candidates.check(full=True):
        raise SystemExit("the frozen candidates changed; validation runs only frozen configurations")
    frozen = json.loads((CANDIDATES / f"{args.candidate}.json").read_text(encoding="utf-8"))
    if frozen["answerer_sha256"] != sealed["candidates"].get(args.candidate):
        raise SystemExit("this candidate was not the one frozen when the set was sealed")
    ledger_path = ROOT / "results" / "bench" / "validation" / f"{args.version}.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else []
    spend_file = f".cache/spend/validation-{args.version}.json"
    for p in args.sets:
        domain, raw = load_set(p)
        cases = [EvalCase.model_validate({k: v for k, v in c.items() if k not in VALIDATION_KEYS}) for c in raw]
        eval_set = EvalSet(domain, p, cases)
        for k in range(args.repeats):
            options = json.loads(json.dumps(frozen["options"]))
            options["provider_options"].update(spend_cap_usd=args.cap, spend_file=spend_file)
            system = build_system(frozen["system"], domain, options)
            system.name = f"{frozen['system']}[{args.candidate}-validation]"
            res = run_eval(system, eval_set, split="validation")
            ledger.append({"config": args.candidate, "mode": "validation", "repeat": k, "domain": domain,
                           "split": "validation", "run": res.run_id})
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            ledger_path.write_text(json.dumps(ledger, indent=1) + "\n", encoding="utf-8")
            print(f"{args.candidate} {domain} repeat {k + 1}: {res.summary['overall'].get('answer_correct_n')}"
                  f"/{res.summary['overall']['n']} -> {res.run_id}")
    print(f"compare with: python scripts/validation_analysis.py --ledger {ledger_path.relative_to(ROOT)} "
          f'--a "A validation" --b "E validation"')
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "seal", "verify", "run"):
        s = sub.add_parser(name)
        s.add_argument("sets", nargs="+", type=Path)
        if name in ("check", "seal"):
            s.add_argument("--provenance", type=Path, required=name == "seal")
        if name != "check":
            s.add_argument("--version", required=True)
        if name == "seal":
            s.add_argument("--role", choices=ROLES, required=True)
        if name == "run":
            s.add_argument("--candidate", choices=("A", "E"), required=True)
            s.add_argument("--repeats", type=int, default=5)
            s.add_argument("--cap", type=float, required=True, help="spending cap in USD for this validation run")
    args = ap.parse_args(argv)
    return {"check": cmd_check, "seal": cmd_seal, "verify": cmd_verify, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
