"""Oracle-evidence diagnosis (P4): answer A's missed questions with the gold passages as evidence.

    python scripts/oracle_evidence.py --spend-cap X

OracleRetrieval (rdagent/systems/pipeline.py) puts each question's gold passages first, then the
structured system's own results as distractors. It reads the answer key, so it is never a system to
report: it separates retrieval misses (fixed by gold evidence) from answering misses (still wrong).
The questions are those configuration A answered wrong in any of its repeats (selected on outcome,
which is fine for diagnosis and is not used to choose a configuration). Same answerer, model and
prompt as A.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from rdagent.evals.runner import RUNS, run_eval
from rdagent.systems import build_system

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "results" / "bench" / "pipeline_compare" / "phase4.json"
OUT = ROOT / "results" / "bench" / "oracle_evidence.json"


def main() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("pc", ROOT / "scripts" / "pipeline_compare.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    ap = argparse.ArgumentParser()
    ap.add_argument("--spend-cap", type=float, required=True)
    args = ap.parse_args()
    entries = [e for e in json.loads(LEDGER.read_text(encoding="utf-8")) if e["config"] == "A" and e["mode"] == "live"]
    missed: dict[tuple[str, str], dict[str, int]] = {}
    for e in entries:
        for line in (RUNS / e["run"] / "cases.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line) if line else None
            if r and r["answerable"] and not r["scores"]["answer_correct"]:
                missed.setdefault((e["domain"], e["split"]), {}).setdefault(r["case_id"], 0)
                missed[(e["domain"], e["split"])][r["case_id"]] += 1
    report = {"questions": {}, "runs": []}
    for (domain, split), cases in sorted(missed.items()):
        es = pc.eval_set(domain, split)
        es = dataclasses.replace(es, cases=[c for c in es.cases if c.id in cases])
        opts = pc.options("A", args.spend_cap)
        system = build_system("oracle+grounded", domain, opts)
        system.name = "oracle+grounded[A]"
        result = run_eval(system, es, split=split)
        report["runs"].append(result.run_dir.name)
        for line in (result.run_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines():
            if line:
                r = json.loads(line)
                report["questions"][r["case_id"]] = {"a_runs_wrong": cases[r["case_id"]], "of_runs": 3,
                                                     "oracle_correct": r["scores"]["answer_correct"],
                                                     "oracle_facts": r["scores"]["facts_covered"]}
    q = report["questions"]
    report["fixed_by_gold_evidence"] = sorted(c for c, v in q.items() if v["oracle_correct"])
    report["still_wrong_with_gold_evidence"] = sorted(c for c, v in q.items() if not v["oracle_correct"])
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(q)} questions: fixed by gold evidence {report['fixed_by_gold_evidence']}; "
          f"still wrong {report['still_wrong_with_gold_evidence']} -> {OUT}")


if __name__ == "__main__":
    main()
