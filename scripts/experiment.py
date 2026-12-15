"""Run system variants on the DEV split and compare them to a reference, with counts.

    python scripts/experiment.py --reference structured structured+evidence "structured+evidence(no-refs)" ...
    python scripts/experiment.py --frozen-reference hybrid(ctx-title)+grounded VARIANT   # compare to the
        frozen baseline's recorded dev run instead of running the reference again (no model calls for it)

A variant is a system name, optionally with answerer options after "|" as JSON:
    'structured+evidence(ratio-0.6)|{"extra_ratio": 0.6}'

Each run goes through the normal harness (results/runs/ and an audit-ledger entry), so every
experiment is on record. The table shows each metric with its count; "halves" splits dev in two (case
ids sorted, alternating) to show whether a change holds on both. The test split is never run here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rdagent.evals.dataset import load_eval_set, load_splits, subset
from rdagent.evals.runner import run_eval
from rdagent.systems import build_system

DOMAINS = ("fda_manufacturing", "insurance")


def run(spec: str, domain: str) -> tuple[str, dict, dict]:
    name, _, opts = spec.partition("|")
    system = build_system(name, domain, json.loads(opts) if opts else None)
    es = subset(load_eval_set(domain), "dev", load_splits())
    result = run_eval(system, es, split="dev")
    rows = {json.loads(x)["case_id"]: json.loads(x)
            for x in (Path(result.run_dir) / "cases.jsonl").read_text(encoding="utf-8").splitlines() if x}
    return result.run_dir.name, result.summary["overall"], rows


def frozen(name: str, domain: str) -> tuple[str, dict, dict]:
    """The latest frozen dev run of a system, read only."""
    root = Path(__file__).resolve().parents[1] / "results" / "frozen"
    for manifest in sorted(root.glob("*/*/run.json"), reverse=True):
        run = json.loads(manifest.read_text(encoding="utf-8"))
        if run["system"]["name"] == name and run["eval_set"] == {**run["eval_set"], "domain": domain, "split": "dev"}:
            summary = json.loads((manifest.parent / "summary.json").read_text(encoding="utf-8"))
            rows = {json.loads(x)["case_id"]: json.loads(x)
                    for x in (manifest.parent / "cases.jsonl").read_text(encoding="utf-8").splitlines() if x}
            return manifest.parent.name, summary["overall"], rows
    raise SystemExit(f"no frozen dev run of {name} for {domain}")


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}%"


def line(spec: str, o: dict, rows: dict, ref_rows: dict | None) -> str:
    ids = sorted(rows)
    ok = {i: rows[i]["scores"]["answer_correct"] for i in ids}
    halves = [sum(ok[i] for i in ids[h::2]) for h in (0, 1)], [len(ids[h::2]) for h in (0, 1)]
    parts = [
        f"answer {o['answer_correct_n']}/{o['n']} ({pct(o['answer_accuracy'])})",
        f"halves {halves[0][0]}/{halves[1][0]} {halves[0][1]}/{halves[1][1]}",
        f"R@5 {pct(o['recall_at_5'])}",
        f"cite P {pct(o['citation_precision'])} R {pct(o['citation_recall'])}",
        f"facts {pct(o['facts_covered'])}",
        f"abst {pct(o['abstention_accuracy'])}",
        f"false-decline {o['false_abstentions']}/{o['n_answerable']}",
        f"false-answer {o['false_answers']}/{o['n_unanswerable']}",
        f"multi {pct(o['multi_doc_answer_accuracy'])} of {o['multi_doc_n']}",
        f"unsupported {pct(o['unsupported_claim_rate'])}",
        f"p50 {o['p50_latency_s'] * 1000:.1f}ms",
    ]
    out = f"  {spec}\n    " + " | ".join(parts)
    if ref_rows is not None:
        better = [i for i in ids if ok[i] and not ref_rows[i]["scores"]["answer_correct"]]
        worse = [i for i in ids if not ok[i] and ref_rows[i]["scores"]["answer_correct"]]
        out += f"\n    vs reference: +{len(better)} {better}  -{len(worse)} {worse}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference")
    ap.add_argument("--frozen-reference", help="system name whose dev run in results/frozen/ is the reference")
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--domain", default="all", choices=["all", *DOMAINS])
    args = ap.parse_args()
    if not (args.reference or args.frozen_reference):
        ap.error("give --reference or --frozen-reference")
    for domain in DOMAINS if args.domain == "all" else (args.domain,):
        print(f"\n== {domain} (dev)")
        if args.frozen_reference:
            run_id, o, ref = frozen(args.frozen_reference, domain)
            print(line(args.frozen_reference + " [frozen reference]", o, ref, None) + f"\n    run {run_id}")
        else:
            run_id, o, ref = run(args.reference, domain)
            print(line(args.reference + " [reference]", o, ref, None) + f"\n    run {run_id}")
        for spec in args.variants:
            run_id, o, rows = run(spec, domain)
            print(line(spec, o, rows, ref) + f"\n    run {run_id}", flush=True)


if __name__ == "__main__":
    main()
