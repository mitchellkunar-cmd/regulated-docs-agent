"""Command line for the eval harness.

    python -m rdagent.evals verify                 check both eval sets against the corpus and their locks
    python -m rdagent.evals lock --domain D        re-pin cited passage hashes (after re-reading them)
    python -m rdagent.evals split                  assign each case to dev or test, once, and record it
    python -m rdagent.evals run --system S --domain D [--split dev|test|all] [--gate]
    python -m rdagent.evals gate --run DIR         check a finished run against floors and the baseline
    python -m rdagent.evals promote --run DIR --reason "..."
    python -m rdagent.evals compare RUN_A RUN_B    scores, latency, tokens and cost side by side
    python -m rdagent.evals audit                  verify the audit ledger's hash chain
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rdagent.evals import audit, compare, gate
from rdagent.evals.dataset import (
    SPLITS,
    assign_new,
    assign_splits,
    build_lock,
    load_eval_set,
    load_lock,
    load_splits,
    lock_path,
    subset,
    verify,
)
from rdagent.evals.runner import LEDGER, RUNS, run_eval
from rdagent.ingest import load_passages
from rdagent.systems import build_system

DOMAINS = ["fda_manufacturing", "insurance"]


def _domains(arg: str) -> list[str]:
    return DOMAINS if arg == "all" else [arg]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rdagent.evals")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--domain", default="all")
    lk = sub.add_parser("lock")
    lk.add_argument("--domain", required=True, choices=DOMAINS)
    lk.add_argument("--ledger", type=Path, default=LEDGER)
    r = sub.add_parser("run")
    r.add_argument("--system", required=True)
    r.add_argument("--options", type=json.loads, default=None,
                   help='system options as JSON, e.g. \'{"retriever": {"windows": {"context": "title"}}}\'')
    r.add_argument("--domain", default="all")
    r.add_argument("--split", default="all", choices=["all", "dev", "test"])
    r.add_argument("--gate", action="store_true", help="fail if the run doesn't pass the regression gate")
    r.add_argument("--runs-dir", type=Path, default=RUNS)
    r.add_argument("--ledger", type=Path, default=LEDGER)
    g = sub.add_parser("gate")
    g.add_argument("--run", type=Path, required=True)
    p = sub.add_parser("promote")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--reason", required=True)
    p.add_argument("--ledger", type=Path, default=LEDGER)
    sp = sub.add_parser("split")
    sp.add_argument("--add-new", action="store_true",
                    help="assign only cases that have no split yet; existing assignments never change")
    sp.add_argument("--ledger", type=Path, default=LEDGER)
    c = sub.add_parser("compare")
    c.add_argument("run_a", type=Path)
    c.add_argument("run_b", type=Path)
    a = sub.add_parser("audit")
    a.add_argument("--ledger", type=Path, default=LEDGER)
    args = ap.parse_args(argv)

    if args.cmd == "verify":
        failed = False
        for d in _domains(args.domain):
            es = load_eval_set(d)
            problems = verify(es, load_passages(d), load_lock(d))
            print(f"{d}: {len(es.cases)} cases, sha256 {es.sha256[:12]}: "
                  f"{'OK' if not problems else f'{len(problems)} problem(s)'}")
            for prob in problems:
                print(f"  - {prob}")
            failed |= bool(problems)
        return 1 if failed else 0

    if args.cmd == "lock":
        es = load_eval_set(args.domain)
        lock = build_lock(es, load_passages(args.domain))
        old = load_lock(args.domain)
        lock_path(args.domain).write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8", newline="\n")
        changed = sorted(k for k in lock if old.get(k) != lock[k])
        audit.append(args.ledger, "eval_set_locked", {
            "domain": args.domain, "eval_set_sha256": es.sha256, "cases": len(es.cases),
            "passages_pinned": len(lock), "passages_changed": changed,
            "lock_sha256": audit.file_digest(lock_path(args.domain)),
        })
        print(f"{args.domain}: pinned {len(lock)} passages ({len(changed)} new or changed)")
        return 0

    if args.cmd == "split":
        if SPLITS.exists():
            if not args.add_new:
                print(f"{SPLITS.name} already exists; splits are assigned once so they can't be reshuffled. "
                      "Use --add-new to assign new cases only.")
                return 1
            existing = json.loads(SPLITS.read_text(encoding="utf-8"))
            ids = [c.id for d in DOMAINS for c in load_eval_set(d).cases]
            new = assign_new(ids, existing["assignments"], existing["salt"])
            existing["assignments"] = dict(sorted({**existing["assignments"], **new}.items()))
            SPLITS.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8", newline="\n")
            audit.append(args.ledger, "splits_extended", {
                "added": new, "splits_sha256": audit.file_digest(SPLITS)})
            print(f"assigned {len(new)} new cases; existing assignments unchanged")
            return 0
        assignments: dict[str, str] = {}
        for d in DOMAINS:
            assignments.update(assign_splits(load_eval_set(d)))
        SPLITS.write_text(json.dumps({"salt": "split-v1", "assignments": dict(sorted(assignments.items()))},
                                     indent=2) + "\n", encoding="utf-8", newline="\n")
        audit.append(args.ledger, "splits_assigned", {
            "dev": sum(v == "dev" for v in assignments.values()),
            "test": sum(v == "test" for v in assignments.values()),
            "splits_sha256": audit.file_digest(SPLITS),
        })
        print(f"assigned {len(assignments)} cases -> {SPLITS.name}")
        return 0

    if args.cmd == "run":
        failed = False
        for d in _domains(args.domain):
            es = subset(load_eval_set(d), args.split, load_splits())
            result = run_eval(build_system(args.system, d, args.options), es, runs_dir=args.runs_dir,
                              ledger=args.ledger, split=args.split)
            o = result.summary["overall"]
            print(f"{d} [{args.split}]: answer accuracy {o['answer_accuracy']}, recall@5 {o['recall_at_5']}, "
                  f"abstention {o['abstention_accuracy']}, errors {o['errors']} -> {result.run_dir}")
            if args.gate:
                problems = gate.check(result.run_dir)
                for prob in problems:
                    print(f"  GATE: {prob}")
                failed |= bool(problems)
        return 1 if failed else 0

    if args.cmd == "gate":
        problems = gate.check(args.run)
        for prob in problems:
            print(f"GATE: {prob}")
        print("PASS" if not problems else "FAIL")
        return 1 if problems else 0

    if args.cmd == "promote":
        print(f"baseline -> {gate.promote(args.run, args.reason, args.ledger)}")
        return 0

    if args.cmd == "compare":
        print(compare.render(compare.load_run(args.run_a), compare.load_run(args.run_b)))
        return 0

    if args.cmd == "audit":
        entries = audit.read_ledger(args.ledger)
        problems = audit.verify_chain(entries)
        print(f"{len(entries)} entries: {'chain intact' if not problems else 'BROKEN'}")
        for prob in problems:
            print(f"  - {prob}")
        return 1 if problems else 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
