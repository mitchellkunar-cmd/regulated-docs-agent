"""Paired, question-clustered comparison of two configurations from recorded runs. No model calls.

    python scripts/validation_analysis.py --a "A live" --b "E replay"          # the phase 4 ledger
    python scripts/validation_analysis.py --ledger L.json --a "A live" --b "E live" --unpaired
    python scripts/validation_analysis.py --a "A live" --b "E replay" --json out.json

A ledger (scripts/pipeline_compare.py) lists runs as {config, mode, repeat, domain, split, run}. A
label is "<config> <mode>" as the report names it. Repeat k of --b is paired with repeat k of --a,
which is exact for replays (same generations) and only approximate for two live configurations.
Runs are read from results/runs/ or, when that is absent, from the frozen archive.

Reported, with the question as the unit throughout (docs/VALIDATION_SPEC.md, protocol step 4):

- correct per run, and a bootstrap interval over questions with each question's runs kept together;
- the paired difference B - A per question, with its bootstrap interval;
- a question-level sign test (each question counts once);
- exact McNemar pooled over repeats, labeled as treating correlated repeats as independent;
- exact McNemar on per-question majority outcomes;
- false answers (answered a question that should be declined) with an exact 95% interval computed
  two ways: over all observations, and over distinct questions, since repeats are not new questions.

This is the analysis the independent validation run will use. On the development ledger it only
re-states phase 4; it does not select anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rdagent.evals.validation import (
    binomial_interval,
    bootstrap_ci,
    clustered_sign_test,
    mcnemar_exact,
    paired_bootstrap_diff,
)

LEDGER = ROOT / "results" / "bench" / "pipeline_compare" / "phase4.json"
RUN_DIRS = (ROOT / "results" / "runs", *sorted((ROOT / "results" / "frozen").glob("*")))


def find_run(run_id: str) -> Path:
    for base in RUN_DIRS:
        if (base / run_id / "cases.jsonl").exists():
            return base / run_id
    raise FileNotFoundError(f"run {run_id} is in neither results/runs/ nor results/frozen/")


def load(ledger: list[dict], label: str) -> dict[int, dict[str, dict]]:
    """repeat -> case_id -> {correct, answerable, abstained}."""
    out: dict[int, dict[str, dict]] = defaultdict(dict)
    for e in ledger:
        if f"{e['config']} {e['mode']}" != label:
            continue
        for line in (find_run(e["run"]) / "cases.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            out[e["repeat"]][c["case_id"]] = {"correct": bool(c["scores"].get("answer_correct")),
                                              "answerable": bool(c["answerable"]),
                                              "abstained": bool(c.get("abstained"))}
    if not out:
        raise SystemExit(f"no runs labeled {label!r} in the ledger")
    return dict(out)


def false_answers(runs: dict[int, dict[str, dict]]) -> dict:
    obs = [(cid, r) for rep in runs.values() for cid, r in rep.items() if not r["answerable"]]
    k = sum(not r["abstained"] for _, r in obs)
    questions = {cid for cid, _ in obs}
    bad_q = {cid for cid, r in obs if not r["abstained"]}
    return {"false_answers": k, "observations": len(obs), "distinct_questions": len(questions),
            "questions_ever_answered": len(bad_q),
            "interval_if_independent": binomial_interval(k, len(obs)) if obs else None,
            "interval_by_question": binomial_interval(len(bad_q), len(questions)) if questions else None}


def analyse(ledger: list[dict], a_label: str, b_label: str, paired: bool = True) -> dict:
    a, b = load(ledger, a_label), load(ledger, b_label)
    cases = sorted(set.intersection(*(set(r) for r in (*a.values(), *b.values()))))

    def per_question(runs, reps):
        return [[runs[k][c]["correct"] for k in reps] for c in cases]

    result = {
        "questions": len(cases),
        a_label: {"correct_per_run": [sum(a[k][c]["correct"] for c in cases) for k in sorted(a)],
                  "mean_ci": bootstrap_ci(per_question(a, sorted(a))), **false_answers(a)},
        b_label: {"correct_per_run": [sum(b[k][c]["correct"] for c in cases) for k in sorted(b)],
                  "mean_ci": bootstrap_ci(per_question(b, sorted(b))), **false_answers(b)},
    }
    if paired:
        reps = sorted(set(a) & set(b))
        if not reps:
            raise SystemExit("no repeat index is shared, so nothing is paired; use --unpaired")
        qa, qb = per_question(a, reps), per_question(b, reps)
        pooled_a = [x for row in qa for x in row]
        pooled_b = [x for row in qb for x in row]
        maj = (len(reps) + 1) // 2
        result["paired"] = {
            "repeats": reps,
            "total_correct": {a_label: sum(pooled_a), b_label: sum(pooled_b)},
            "difference_question_runs": sum(pooled_b) - sum(pooled_a),
            "difference_per_run": round((sum(pooled_b) - sum(pooled_a)) / len(reps), 2),
            "bootstrap_diff": paired_bootstrap_diff(qa, qb),
            "question_sign_test": clustered_sign_test(qa, qb),
            "mcnemar_pooled_over_repeats": {**mcnemar_exact(pooled_a, pooled_b),
                                            "caution": "treats correlated repeats of a question as independent"},
            "mcnemar_majority": mcnemar_exact([sum(r) >= maj for r in qa], [sum(r) >= maj for r in qb]),
        }
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ledger", type=Path, default=LEDGER)
    ap.add_argument("--a", required=True, help='baseline label, e.g. "A live"')
    ap.add_argument("--b", required=True, help='candidate label, e.g. "E replay"')
    ap.add_argument("--unpaired", action="store_true", help="the two sets of runs are not paired")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    result = analyse(json.loads(args.ledger.read_text(encoding="utf-8")), args.a, args.b, not args.unpaired)
    text = json.dumps(result, indent=1)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
