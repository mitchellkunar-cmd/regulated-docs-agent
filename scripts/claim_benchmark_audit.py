"""Audit the claim benchmark's calibration/evaluation split for shared sources (E21).

    python scripts/claim_benchmark_audit.py      # writes results/bench/claim_benchmark_audit.json

Counts, for the split the E18 numbers used (hash of each item's id), how many source passages and
source sentences have items in both halves, and how many evaluation items are perturbations of a
sentence whose verbatim or other perturbations sit in the calibration half. Then the same for the
grouped split (by source passage) that E21 reports.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "evals" / "claims" / "claims.jsonl"
OUT = ROOT / "results" / "bench" / "claim_benchmark_audit.json"


def group_half(passage_id: str) -> str:
    return "calibration" if int(hashlib.sha256(passage_id.encode()).hexdigest(), 16) % 2 == 0 else "evaluation"


def audit(items: list[dict], half_of) -> dict:
    by_passage, by_sentence = defaultdict(set), defaultdict(set)
    for i in items:
        by_passage[i["passage_id"]].add(half_of(i))
        if i.get("source_sentence"):
            by_sentence[(i["passage_id"], i["source_sentence"])].add(half_of(i))
    evl = [i for i in items if half_of(i) == "evaluation"]
    related = sum(1 for i in evl if i.get("source_sentence")
                  and "calibration" in by_sentence[(i["passage_id"], i["source_sentence"])])
    return {
        "passages": len(by_passage), "passages_in_both_halves": sum(len(v) == 2 for v in by_passage.values()),
        "source_sentences": len(by_sentence),
        "sentences_in_both_halves": sum(len(v) == 2 for v in by_sentence.values()),
        "evaluation_items": len(evl),
        "evaluation_items_with_a_related_calibration_item": related,
        "counts": {h: {lab: sum(1 for i in items if half_of(i) == h and i["label"] == lab)
                       for lab in ("supported", "unsupported")} for h in ("calibration", "evaluation")},
    }


def main() -> None:
    items = [json.loads(x) for x in ITEMS.read_text(encoding="utf-8").splitlines() if x.strip()]
    report = {"hash_split_E18": audit(items, lambda i: i["half"]),
              "group_split_E21": audit(items, lambda i: group_half(i["passage_id"]))}
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
