"""Unsupported-claim acceptance at the answer level (E29): judge the claims a configuration put in its
answers that scorer v1's lexical claim check flags, with judges independent of the configuration's gate.

    python scripts/accepted_claims_audit.py --judge claude-sonnet-5-5 --spend-cap X

For every run of configurations E (and B, D) in the comparison ledger, each answer claim that the
scorer's lexical check (verify.py) marks unsupported is judged against the passages it cites by the
local NLI judge (independent) and optionally a different Claude model (same family as the Haiku gate,
so not independent alone). Writes results/bench/accepted_claims_audit.csv (human column empty) and a
summary. A's runs have no such claims: its gate is that same lexical check.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rdagent.answer.semantic import labeled_evidence
from rdagent.answer.verify import evidence_text, verify_claim
from rdagent.evals.judges import AnthropicJudge, NLIJudge, independence
from rdagent.evals.runner import RUNS
from rdagent.ingest import load_passages
from rdagent.metadata import load_metadata

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "results" / "bench" / "pipeline_compare" / "phase4.json"
OUT = ROOT / "results" / "bench" / "accepted_claims_audit.csv"
SUMMARY = ROOT / "results" / "bench" / "accepted_claims_audit.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge")
    ap.add_argument("--spend-cap", type=float)
    args = ap.parse_args()
    passages = {d: load_passages(d) for d in ("fda_manufacturing", "insurance")}
    meta = {d: load_metadata(d) for d in passages}
    rows, seen, totals = [], set(), {}
    for e in json.loads(LEDGER.read_text(encoding="utf-8")):
        if e["config"] not in ("B", "D", "E"):
            continue
        label = f"{e['config']} {e['mode']} rep{e['repeat']}"
        ps = passages[e["domain"]]
        for line in (RUNS / e["run"] / "cases.jsonl").read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            r = json.loads(line)
            for c in r.get("claims") or []:
                ids = [x for x in c["citations"] if x in ps]
                totals.setdefault(label, [0, 0])
                totals[label][0] += 1
                if verify_claim(c["text"], [evidence_text(ps[x]) for x in ids]).supported:
                    continue
                totals[label][1] += 1
                key = (r["case_id"], c["text"])
                if key in seen:
                    continue
                seen.add(key)
                texts = [labeled_evidence(ps[x], meta[e["domain"]][ps[x].doc_id].title
                                          if ps[x].doc_id in meta[e["domain"]] else None) for x in ids]
                rows.append({"case_id": r["case_id"], "first_seen_in": label, "claim": c["text"],
                             "citations": " ".join(ids), "passages": "\n\n".join(texts), "human_verdict": ""})
    judges = [NLIJudge()]
    if args.judge:
        from rdagent.answer.providers import provider_from_name

        judges.append(AnthropicJudge(provider_from_name(args.judge, effort="low", spend_cap_usd=args.spend_cap,
                                                         spend_file=".cache/spend/phase-p4.json")))
    usd = 0.0
    for row in rows:
        for j in judges:
            v = j.judge_claim(row["claim"], row["passages"].split("\n\n") if row["passages"] else [])
            row[f"judge_{j.info.family}"] = v.verdict
            usd += v.usd
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["case_id"])
        w.writeheader()
        w.writerows(rows)
    gate = {"family": "anthropic", "model": "claude-haiku-5-5"}
    summary = {"claims_and_lexically_flagged_by_run": {k: f"{v[1]}/{v[0]}" for k, v in totals.items()},
               "distinct_flagged_claims": len(rows), "judge_usd": round(usd, 6), "judges": {}}
    for j in judges:
        col = f"judge_{j.info.family}"
        summary["judges"][col] = {"independence": independence(gate, j.info), "model": j.info.model,
                                  "not_supported": sum(r[col] != "supported" for r in rows), "of": len(rows)}
    if len(judges) > 1:
        summary["both_judges_not_supported"] = sorted(
            {r["case_id"] for r in rows if all(r[f"judge_{j.info.family}"] != "supported" for j in judges)})
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), f"-> {OUT}")


if __name__ == "__main__":
    main()
