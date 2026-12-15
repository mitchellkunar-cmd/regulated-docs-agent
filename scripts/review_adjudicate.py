"""Merge blind-review labels, list disagreements, and only then compare with the automated scorers.

    python scripts/review_adjudicate.py review-A.csv review-B.csv                    # agreement + disagreements
    python scripts/review_adjudicate.py review-A.csv review-B.csv --adjudicated adj.csv   # final labels + scorers

Step 1 (two reviewer CSVs exported from results/review/blind_review.html): per-dimension agreement
(raw and Cohen's kappa) and results/review/disagreements.csv, one row per item and dimension where
the reviewers differ, with a blank "final" column for the adjudicator.

Step 2 (with --adjudicated, the disagreements file with "final" filled in): the final label is the
reviewers' shared label, or the adjudicator's where they differed. Items still uncertain stay
uncertain and are reported, not dropped. Only now is key.json read, to join scorer v1 and v2
verdicts, and their agreement with the final factual-correctness label is reported as TPR/TNR
(correct = positive; partly correct and incorrect = negative; uncertain excluded and counted).
No label is ever generated here.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from rdagent.evals.judge import judge_agreement

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "results" / "review"


def read(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def merge(r1: dict, r2: dict, dims: list[str]) -> tuple[dict, list[dict], dict]:
    final: dict[str, dict[str, str]] = {}
    disagreements, stats = [], {}
    shared = sorted(set(r1) & set(r2))
    for d in dims:
        both = [i for i in shared if r1[i].get(d) and r2[i].get(d)]  # a blank label is no agreement
        a = [r1[i][d] for i in both]
        b = [r2[i][d] for i in both]
        stats[d] = {"items": len(both), "blank": len(shared) - len(both), "agree": sum(x == y for x, y in zip(a, b, strict=True)), "kappa": kappa(a, b)}
    for i in shared:
        final[i] = {}
        for d in dims:
            x, y = r1[i].get(d, ""), r2[i].get(d, "")
            if x == y and x:
                final[i][d] = x
            else:
                disagreements.append({"item_id": i, "dimension": d, "reviewer_1": x, "reviewer_2": y,
                                      "notes_1": r1[i].get("notes", ""), "notes_2": r2[i].get("notes", ""),
                                      "final": ""})
    return final, disagreements, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reviews", nargs=2, type=Path)
    ap.add_argument("--adjudicated", type=Path)
    args = ap.parse_args()
    dims = [d[0] for d in json.loads((REVIEW / "dimensions.json").read_text(encoding="utf-8"))]
    r1, r2 = (read(p) for p in args.reviews)
    final, disagreements, stats = merge(r1, r2, dims)
    for d, s in stats.items():
        print(f"{d:12s} agree {s['agree']}/{s['items']}  kappa {s['kappa']}")
    if not args.adjudicated:
        out = REVIEW / "disagreements.csv"
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(disagreements[0]) if disagreements else ["item_id"])
            w.writeheader()
            w.writerows(disagreements)
        print(f"{len(disagreements)} disagreements -> {out}; fill in 'final', then rerun with --adjudicated")
        return
    with args.adjudicated.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("final"):
                final.setdefault(row["item_id"], {})[row["dimension"]] = row["final"]
    unresolved = sum(1 for i in final for d in dims if not final[i].get(d))
    key = json.loads((REVIEW / "key.json").read_text(encoding="utf-8"))  # unblinding happens only here
    report: dict = {"agreement": stats, "unresolved_labels": unresolved, "scorers": {}}
    for scorer in ("v1_correct", "v2_correct"):
        pairs, uncertain = [], 0
        for i, labels in final.items():
            c = labels.get("correct", "")
            if c in ("", "uncertain"):
                uncertain += 1
                continue
            pairs.append((c == "correct", key[i][scorer] in ("True", "true", "1")))
        entry: dict = {"labeled": len(pairs), "uncertain_or_missing": uncertain}
        if pairs and any(h for h, _ in pairs) and any(not h for h, _ in pairs):
            a = judge_agreement([h for h, _ in pairs], [s for _, s in pairs])
            entry.update(tpr=round(a.true_positive_rate, 3), tnr=round(a.true_negative_rate, 3),
                         n_positive=a.n_positive, n_negative=a.n_negative)
        report["scorers"][scorer] = entry
    out = REVIEW / "adjudicated.json"
    out.write_text(json.dumps({"report": report, "final": final}, indent=2), encoding="utf-8")
    print(json.dumps(report["scorers"], indent=2), f"-> {out}")


if __name__ == "__main__":
    main()
