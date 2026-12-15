"""Agreement among human reviewers, and only then between people and the automated verdicts.

    python scripts/human_label_agreement.py verification_audit                # reviewers vs each other
    python scripts/human_label_agreement.py verification_audit --automated    # then vs scorers / judges

Reads evals/human_labels/<dataset>.jsonl (written by the demo's Human review tab). Step 1 reports,
per dimension, how often reviewers who labeled the same item agree, and lists the disagreements for
adjudication. Step 2 (--automated) reads the automated verdicts from the dataset's source CSV only now,
and reports their agreement with the human label. It uses items where every reviewer agrees and the
label is yes or no; uncertain, partial, N/A and disagreements are counted and excluded, never guessed.

No label is generated here. With no human labels the script says so and stops.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rdagent.app.review import DATASETS, ReviewStore, _item_id

# (human dimension, automated column, value that means "yes" for the automated side)
AUTOMATED = {
    "scorer_calibration": [("overall_correct", "v1_correct", "True"), ("overall_correct", "v2_correct", "True")],
    "verification_audit": [("claim_entailment", "judge_local-nli", "supported"),
                           ("claim_entailment", "judge_anthropic", "supported"),
                           ("claim_entailment", "gate_reason", "")],  # the gate rejected every item: "no"
    "accepted_claims_audit": [("claim_entailment", "judge_local-nli", "supported"),
                              ("claim_entailment", "judge_anthropic", "supported")],
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", choices=sorted(DATASETS))
    ap.add_argument("--automated", action="store_true", help="also compare with the automated verdicts")
    args = ap.parse_args(argv)
    ds = DATASETS[args.dataset]
    latest = ReviewStore().latest(ds.id)
    if not latest:
        print(f"{ds.id}: no human labels yet (evals/human_labels/{ds.id}.jsonl). Nothing to compare.")
        return 0
    by_item: dict[str, dict[str, dict]] = defaultdict(dict)
    for (item, reviewer), rec in latest.items():
        by_item[item][reviewer] = rec
    print(f"{ds.id}: {len(by_item)} items labeled by {len({r for (_, r) in latest})} reviewer(s)")

    final: dict[str, dict[str, str]] = defaultdict(dict)
    for dim in ds.dimensions:
        pairs = agree = 0
        for item, recs in by_item.items():
            vals = [r.get(dim, "") for r in recs.values() if r.get(dim)]
            if len(vals) >= 2:
                pairs += 1
                agree += len(set(vals)) == 1
                if len(set(vals)) > 1:
                    print(f"  DISAGREE {dim} {item}: {', '.join(f'{rv}={r.get(dim)}' for rv, r in recs.items())}")
            if vals and len(set(vals)) == 1:
                final[item][dim] = vals[0]
        print(f"  {dim}: reviewers agree on {agree} of {pairs} items labeled by two or more")

    if not args.automated:
        return 0
    with ds.path.open(encoding="utf-8", newline="") as f:
        rows = {_item_id(ds, r): r for r in csv.DictReader(f)}
    for dim, col, yes in AUTOMATED[ds.id]:
        counts, excluded = Counter(), Counter()
        for item, labels in final.items():
            human = labels.get(dim)
            if human not in ("yes", "no"):
                excluded[human or "blank"] += 1
                continue
            auto = rows[item].get(col, "")
            auto_yes = (auto == yes) if col != "gate_reason" else False
            counts[(human == "yes", auto_yes)] += 1
        tp, tn = counts[(True, True)], counts[(False, False)]
        pos, neg = tp + counts[(True, False)], tn + counts[(False, True)]
        print(f"  {col} vs human {dim}: agree {tp + tn} of {pos + neg}; "
              f"human-yes kept by automated {tp}/{pos}; human-no rejected by automated {tn}/{neg}; "
              f"excluded {dict(excluded)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
