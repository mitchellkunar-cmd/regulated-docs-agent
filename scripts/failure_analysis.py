"""Attribute every question in a run to the stage that lost it.

    python scripts/failure_analysis.py results/runs/<run> [results/runs/<run> ...] [--cases]

For each answerable question, the first stage that failed:
  false_abstention   the system declined a question the documents answer
  retrieval_miss     no gold passage in the top 5
  not_cited          a gold passage was retrieved, but the answer cited none
  facts_missing      a gold passage was cited, but not every required fact is in the answer text;
                     split by where the missing facts live: in a retrieved-but-uncited passage, or in
                     a gold passage that was never retrieved
  correct
For each unanswerable question: correct_abstention or false_answer.

Reads the run's cases.jsonl and the eval set's required facts and gold passages. Changes nothing.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from rdagent.evals.dataset import load_eval_set, normalize
from rdagent.ingest import load_passages


def classify(row: dict, case, passages: dict) -> tuple[str, list[str]]:
    if not case.answerable:
        return ("correct_abstention" if row["abstained"] else "false_answer"), []
    if row["status"] == "error":
        return "error", []
    gold = [c.passage_id for c in case.gold_citations]
    top5, cited = row["retrieved"][:5], row["citations"]
    missing = [f for f in case.required_facts if normalize(f) not in normalize(row["answer"] or "")]
    if row["abstained"]:
        stage = "false_abstention"
    elif not set(gold) & set(top5):
        stage = "retrieval_miss"
    elif not set(gold) & set(cited):
        stage = "not_cited"
    elif missing:
        # Where do the missing facts live?
        homes = []
        for f in missing:
            home = [g for g in gold if g in passages and normalize(f) in normalize(passages[g].text)]
            homes.append("retrieved" if set(home) & set(top5) else "unretrieved")
        stage = "facts_missing:" + ("in_retrieved" if "unretrieved" not in homes else "in_unretrieved")
    else:
        stage = "correct"
    return stage, missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--cases", action="store_true", help="list each question's stage")
    args = ap.parse_args()
    for run in args.runs:
        manifest = json.loads((run / "run.json").read_text(encoding="utf-8"))
        domain = manifest["eval_set"]["domain"]
        cases = {c.id: c for c in load_eval_set(domain).cases}
        passages = load_passages(domain)
        rows = [json.loads(x) for x in (run / "cases.jsonl").read_text(encoding="utf-8").splitlines() if x]
        stages: Counter = Counter()
        by_cat: dict[str, Counter] = {}
        detail = []
        for row in rows:
            case = cases[row["case_id"]]
            stage, missing = classify(row, case, passages)
            stages[stage] += 1
            by_cat.setdefault(case.category.value, Counter())[stage] += 1
            detail.append((row["case_id"], case.category.value, stage, missing))
        print(f"\n{manifest['system']['name']} {domain} [{manifest['eval_set']['split']}] "
              f"{len(rows)} questions ({run.name})")
        for stage, n in stages.most_common():
            print(f"  {stage:34s} {n:3d}  ({n / len(rows):.0%})")
        for cat, cnt in sorted(by_cat.items()):
            print(f"    {cat:16s} " + ", ".join(f"{s} {n}" for s, n in cnt.most_common()))
        if args.cases:
            for cid, cat, stage, missing in detail:
                if stage not in ("correct", "correct_abstention"):
                    print(f"    {cid} [{cat}] {stage} missing={missing}")


if __name__ == "__main__":
    main()
