"""Every claim-verifier result with its denominator, for both splits and every half (no model calls).

    python scripts/claim_denominators.py

Reads the per-item scores the benchmark wrote (results/bench/claim_verifiers_grouped_items.jsonl; the
verdicts don't depend on the split, only the NLI window and threshold do) and the item halves of the
original hash split (evals/claims/claims.jsonl). Writes results/bench/claim_verification_denominators.json.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "results" / "bench" / "claim_verifiers_grouped_items.jsonl"
CLAIMS = ROOT / "evals" / "claims" / "claims.jsonl"
OUT = ROOT / "results" / "bench" / "claim_verification_denominators.json"
# the NLI setting each split's calibration half chose (claim_verifiers.json, claim_verifiers_grouped.json)
NLI = {"hash": ("nli_w2", 0.99), "group": ("nli_w1", 0.99)}


def accepted(row: dict, verifier: str, split: str) -> bool:
    if verifier == "nli":
        key, t = NLI[split]
        return row[key] >= t
    return bool(row[verifier])


def counts(rows: list[dict], verifier: str, split: str) -> dict[str, str]:
    uns = [r for r in rows if r["label"] == "unsupported"]
    sup = [r for r in rows if r["label"] == "supported"]
    ua = sum(accepted(r, verifier, split) for r in uns)
    sr = sum(not accepted(r, verifier, split) for r in sup)
    return {"unsupported_accepted": f"{ua}/{len(uns)}", "supported_rejected": f"{sr}/{len(sup)}"}


def main() -> None:
    rows = [json.loads(x) for x in ITEMS.read_text(encoding="utf-8").splitlines() if x]
    hash_half = {i["id"]: i["half"] for i in map(json.loads, CLAIMS.read_text(encoding="utf-8").splitlines()) if i}
    report: dict = {"verifiers": ["lexical_deployed", "nli", "llm"], "nli_settings": NLI, "splits": {}}
    for split in ("hash", "group"):
        half = (lambda r: hash_half[r["id"]]) if split == "hash" else (lambda r: r["half"])
        report["splits"][split] = {
            h: {v: counts([r for r in rows if h == "all" or half(r) == h], v, split) for v in report["verifiers"]}
            for h in ("calibration", "evaluation", "all")}
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[f"{r['type']} ({r['label']})"].append(r)
    report["by_type_all_408"] = {
        t: {"n": len(rs), **{v: sum(accepted(r, v, "group") for r in rs) for v in report["verifiers"]}}
        for t, rs in sorted(by_type.items())}
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for split, halves in report["splits"].items():
        for h, vs in halves.items():
            print(split, h, {v: (c["unsupported_accepted"], c["supported_rejected"]) for v, c in vs.items()})
    print("accepted, by type, all 408 items (NLI at the grouped split's setting):")
    for t, c in report["by_type_all_408"].items():
        print(f"  {t:30s} {c}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
