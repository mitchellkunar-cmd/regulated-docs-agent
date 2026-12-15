"""Verification modes compared on the claim benchmark's grouped evaluation half (E22).

    python scripts/verifier_modes_bench.py --spend-cap 0.60

Modes (rdagent/answer/verification.py SemanticBackend), each with and without the deterministic
modality signals passed as notes:

    parallel    one call per claim, at most 4 at a time. Its verdicts are the "individual" mode's
                verdicts (same prompt, one claim per call); its wall time per group is measured, and the
                sum of its call times is the sequential (individual) wall time
    batched     one call per group of claims

Groups stand in for an answer's claims: the evaluation items of one source passage, shuffled with a
fixed seed, in chunks of at most 6. Limitation: a group can hold a sentence and a perturbation of
the same sentence side by side, which a real answer would not.

Only the grouped evaluation half is used (147 unsupported, 54 supported; no passage shared with the
calibration half). Calls go through the transactional cap in .cache/spend/phase-p4.json; results are
cached in results/bench/verifier_modes_cache.jsonl, so a rerun spends nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

from rdagent.answer.modality import signals
from rdagent.answer.semantic import labeled_evidence
from rdagent.answer.verification import BATCH_SYSTEM, Item, SemanticBackend, Usage
from rdagent.ingest import load_passages
from rdagent.metadata import load_metadata

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "evals" / "claims" / "claims.jsonl"
CACHE = ROOT / "results" / "bench" / "verifier_modes_cache.jsonl"
OUT = ROOT / "results" / "bench" / "verifier_modes.json"
SPEND_FILE = ".cache/spend/phase-p4.json"
MODES = [("parallel", True), ("parallel", False), ("batched", True), ("batched", False)]


def grouped_half(i: dict) -> str:
    h = int(hashlib.sha256(i["passage_id"].encode()).hexdigest(), 16)
    return "calibration" if h % 2 == 0 else "evaluation"


def groups_of(items: list[dict], size: int = 6, seed: int = 22) -> list[list[dict]]:
    by_passage: dict[str, list[dict]] = defaultdict(list)
    for i in items:
        by_passage[i["passage_id"]].append(i)
    rng = random.Random(seed)
    out = []
    for pid in sorted(by_passage):
        xs = sorted(by_passage[pid], key=lambda x: x["id"])
        rng.shuffle(xs)
        out += [xs[k:k + size] for k in range(0, len(xs), size)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--spend-cap", type=float, required=True)
    args = ap.parse_args()
    items = [json.loads(x) for x in CLAIMS.read_text(encoding="utf-8").splitlines() if x.strip()]
    items = [i for i in items if grouped_half(i) == "evaluation"]
    passages = {**load_passages("fda_manufacturing"), **load_passages("insurance")}
    meta = {**load_metadata("fda_manufacturing"), **load_metadata("insurance")}
    texts = {pid: labeled_evidence(passages[pid], meta[passages[pid].doc_id].title
                                   if passages[pid].doc_id in meta else None)
             for pid in {i["passage_id"] for i in items}}
    sigs = {i["id"]: signals(i["claim"], [passages[i["passage_id"]].text]) for i in items}
    groups = groups_of(items)

    cache: dict[str, dict] = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            cache[r["key"]] = r
    provider = None
    report: dict = {"items": len(items), "supported": sum(i["label"] == "supported" for i in items),
                    "groups": len(groups), "model": args.model, "effort": "low",
                    "batch_prompt_sha": hashlib.sha256(BATCH_SYSTEM.encode()).hexdigest()[:12], "modes": {}}
    with CACHE.open("a", encoding="utf-8") as f:
        for mode, use in MODES:
            label = f"{mode}{'+signals' if use else ''}"
            verdicts, walls, seq, usd, calls = {}, [], [], 0.0, 0
            for g in groups:
                key = f"{label}|{args.model}|" + ",".join(i["id"] for i in g)
                if key not in cache:
                    if provider is None:
                        from rdagent.answer.providers import provider_from_name

                        provider = provider_from_name(args.model, effort="low", spend_cap_usd=args.spend_cap,
                                                      spend_file=SPEND_FILE)
                    backend = SemanticBackend(provider, mode, use_signals=use)
                    usage = Usage()
                    t = time.perf_counter()
                    vs = backend.verify([Item(i["claim"], [i["passage_id"]], sigs[i["id"]]) for i in g], texts, usage)
                    cache[key] = {"key": key, "verdicts": [v.label for v in vs], "wall_ms": (time.perf_counter() - t) * 1000,
                                  "sum_call_ms": usage.ms, "usd": usage.usd, "calls": usage.calls,
                                  "errors": sum(v.reason.startswith("verifier error") for v in vs)}
                    f.write(json.dumps(cache[key]) + "\n")
                    f.flush()
                r = cache[key]
                for i, v in zip(g, r["verdicts"], strict=True):
                    verdicts[i["id"]] = v
                walls.append(r["wall_ms"])
                seq.append(r["sum_call_ms"])
                usd += r["usd"]
                calls += r["calls"]
            uns = [i for i in items if i["label"] == "unsupported"]
            sup = [i for i in items if i["label"] == "supported"]
            by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for i in items:
                by_type[i["type"]][0] += verdicts[i["id"]] == "supported"
                by_type[i["type"]][1] += 1
            report["modes"][label] = {
                "unsupported_accepted": f"{sum(verdicts[i['id']] == 'supported' for i in uns)}/{len(uns)}",
                "supported_rejected": f"{sum(verdicts[i['id']] != 'supported' for i in sup)}/{len(sup)}",
                "accepted_by_type": {t: f"{a}/{n}" for t, (a, n) in sorted(by_type.items())},
                "calls": calls, "usd": round(usd, 6),
                "group_wall_ms_p50": round(statistics.median(walls)), "group_wall_ms_p95": round(sorted(walls)[int(0.95 * len(walls))]),
                "group_sequential_ms_p50": round(statistics.median(seq)),
                "group_sequential_ms_p95": round(sorted(seq)[int(0.95 * len(seq))]),
            }
            m = report["modes"][label]
            print(f"{label:18s} UA {m['unsupported_accepted']:>7s} SR {m['supported_rejected']:>6s} calls {calls:>4d} "
                  f"${usd:.4f}  wall p50/p95 {m['group_wall_ms_p50']}/{m['group_wall_ms_p95']} ms  "
                  f"sequential p50/p95 {m['group_sequential_ms_p50']}/{m['group_sequential_ms_p95']} ms")
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
