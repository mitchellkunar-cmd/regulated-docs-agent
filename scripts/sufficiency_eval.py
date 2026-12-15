"""Run a system on the evidence-sufficiency development cases and score the outcome it chose.

    python scripts/sufficiency_eval.py "hybrid(ctx-title)+grounded|{json options}" [...more systems]

Each case in evals/sufficiency/cases.yaml names the expected outcome and the outcomes that also count
as handled correctly. A case is handled correctly when the system's outcome is acceptable and, for an
answered outcome on an answerable case, every core fact is in the answer. Systems without outcomes
(the v1 grounded answerer) are mapped: declined -> insufficient_evidence; support "partial" ->
supported_with_limitations; "ambiguous" -> clarification_required; "conflicting" ->
conflicting_evidence; otherwise supported.

Runs go through the standard harness (traces, audit ledger) with split "sufficiency". Scorer v1 is
reported alongside, unchanged.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from rdagent.evals.dataset import EvalSet, normalize
from rdagent.evals.runner import run_eval
from rdagent.evals.schema import EvalCase

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "evals" / "sufficiency" / "cases.yaml"
DOMAINS = ("fda_manufacturing", "insurance")
V1_MAP = {"partial": "supported_with_limitations", "ambiguous": "clarification_required",
          "conflicting": "conflicting_evidence"}


def load(domain: str) -> tuple[EvalSet, dict[str, dict]]:
    raw = [c for c in yaml.safe_load(CASES.read_text(encoding="utf-8"))["cases"] if c["domain"] == domain]
    cases = []
    for c in raw:
        docs = {s.partition("#")[0] for s in c["sources"]}
        category = ("not_in_corpus" if not c["answerable"] else "multi_doc" if len(docs) >= 2 else "single_doc")
        cases.append(EvalCase(id=c["id"], domain=domain, question=c["question"], category=category,
                              answerable=c["answerable"],
                              gold_citations=c["sources"] if c["answerable"] else [],
                              required_facts=c.get("core_facts", []) if c["answerable"] else [],
                              tags=[c["mode"]], notes=c.get("notes", "")))
    return EvalSet(domain, CASES, cases), {c["id"]: c for c in raw}


def outcome_of(row: dict) -> str:
    if row.get("outcome"):
        return row["outcome"]
    if row["abstained"]:
        return "insufficient_evidence"
    return V1_MAP.get(row.get("support") or "", "supported")


def make_system(spec: str, domain: str):
    from rdagent.systems import build_system

    name, _, opts = spec.partition("|")
    return build_system(name, domain, json.loads(opts) if opts else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    report = []
    for spec in args.systems:
        label = spec.partition("|")[0]
        by_mode: dict[str, list[bool]] = defaultdict(list)
        outcomes, rows_out, runs, v1 = Counter(), [], [], 0
        for domain in DOMAINS:
            es, raw = load(domain)
            result = run_eval(make_system(spec, domain), es, split="sufficiency")
            runs.append(result.run_dir.name)
            for row in map(json.loads, (Path(result.run_dir) / "cases.jsonl").read_text(encoding="utf-8").splitlines()):
                case = raw[row["case_id"]]
                got = outcome_of(row)
                facts_ok = all(normalize(f) in normalize(row["answer"] or "") for f in case.get("core_facts", []))
                answered = got not in ("insufficient_evidence", "unreliable_extraction")
                ok = got in case["acceptable"] and (not (answered and case["answerable"]) or facts_ok)
                by_mode[case["mode"]].append(ok)
                outcomes[(case["expected"], got)] += 1
                v1 += bool(row["scores"]["answer_correct"])
                rows_out.append({"case": row["case_id"], "mode": case["mode"], "expected": case["expected"],
                                 "got": got, "ok": ok, "facts_ok": facts_ok, "support": row.get("support"),
                                 "reasons": (row.get("sufficiency") or {}).get("reasons")})
        total = sum(sum(v) for v in by_mode.values())
        n = sum(len(v) for v in by_mode.values())
        print(f"\n{label}: {total}/{n} handled correctly (scorer v1: {v1}/{n})")
        for mode, v in sorted(by_mode.items()):
            print(f"  {mode}: {sum(v)}/{len(v)}")
        for r in rows_out:
            if not r["ok"]:
                print(f"    x {r['case']} [{r['mode']}] expected {r['expected']}, got {r['got']}"
                      f"{'' if r['facts_ok'] else ' (core facts missing)'}"
                      f"{': ' + '; '.join(r['reasons'])[:140] if r['reasons'] else ''}")
        print(f"  runs: {', '.join(runs)}")
        report.append({"system": spec, "handled": total, "n": n, "scorer_v1_correct": v1,
                       "by_mode": {m: [sum(v), len(v)] for m, v in by_mode.items()}, "rows": rows_out, "runs": runs})
    if args.json:
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
