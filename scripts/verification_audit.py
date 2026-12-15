"""Audit what semantic verification rejected in the replayed runs (E24).

    python scripts/verification_audit.py [--judge claude-sonnet-5-5 --spend-cap X]

For every claim the semantic pipeline rejected at the semantic stage, in every replayed B/D/E run of
the comparison ledger, write a row with the claim, its cited passage text and the gate's reason to
results/bench/verification_audit.csv, for blind human labeling (the verdict column is empty).

Two automated second opinions are recorded alongside, never in place of human labels:
  - the local NLI judge (independent family; known to over-reject, E18);
  - optionally a different Claude model (--judge; same family as the gate, so not independent alone).
The rejected claims of answers that scorer v1 counted correct in A and wrong after verification are
flagged: they are the cost of verification in the headline accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rdagent.evals.judges import AnthropicJudge, NLIJudge, independence
from rdagent.evals.runner import RUNS
from rdagent.ingest import load_passages
from rdagent.metadata import load_metadata

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "results" / "bench" / "pipeline_compare" / "phase4.json"
OUT = ROOT / "results" / "bench" / "verification_audit.csv"
SUMMARY = ROOT / "results" / "bench" / "verification_audit.json"
GATE = {"family": "anthropic", "model": "claude-haiku-5-5"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge")
    ap.add_argument("--spend-cap", type=float)
    args = ap.parse_args()
    from rdagent.answer.semantic import labeled_evidence

    entries = json.loads(LEDGER.read_text(encoding="utf-8"))
    a_runs = {(e["domain"], e["split"], e["repeat"]): e["run"] for e in entries if e["config"] == "A"}
    passages = {d: load_passages(d) for d in ("fda_manufacturing", "insurance")}
    meta = {d: load_metadata(d) for d in passages}
    rows, seen = [], set()
    for e in entries:
        if e["mode"] != "replay" or e["config"] not in ("B", "D", "E"):
            continue
        a_rows = {json.loads(x)["case_id"]: json.loads(x)
                  for x in (RUNS / a_runs[(e["domain"], e["split"], e["repeat"])] / "cases.jsonl")
                  .read_text(encoding="utf-8").splitlines() if x}
        cur = {json.loads(x)["case_id"]: json.loads(x)
               for x in (RUNS / e["run"] / "cases.jsonl").read_text(encoding="utf-8").splitlines() if x}
        for t in map(json.loads, (RUNS / e["run"] / "traces.jsonl").read_text(encoding="utf-8").splitlines()):
            cid = t["case_id"]
            lost = a_rows[cid]["scores"]["answer_correct"] and not cur[cid]["scores"]["answer_correct"]
            for s in t["spans"]:
                if s["name"] != "semantic_verify":
                    continue
                for c in s["attributes"].get("claims", []):
                    if c["status"] == "kept" or c["stage"] != "semantic":
                        continue
                    key = (cid, c["statement"])
                    if key in seen:
                        continue
                    seen.add(key)
                    ps = passages[e["domain"]]
                    texts = [labeled_evidence(ps[i], meta[e["domain"]][ps[i].doc_id].title
                                              if ps[i].doc_id in meta[e["domain"]] else None)
                             for i in c["passage_ids"] if i in ps]
                    rows.append({"case_id": cid, "config": e["config"], "lost_v1_correct": lost,
                                 "claim": f'{c["statement"]} "{c["quote"]}"', "passage_ids": " ".join(c["passage_ids"]),
                                 "gate_reason": c["reason"], "signals": "; ".join(c.get("signals") or []),
                                 "passages": "\n\n".join(texts), "human_verdict": ""})
    nli = NLIJudge()
    judges = [nli]
    if args.judge:
        from rdagent.answer.providers import provider_from_name

        judges.append(AnthropicJudge(provider_from_name(args.judge, effort="low", spend_cap_usd=args.spend_cap,
                                                         spend_file=".cache/spend/phase-p4.json")))
    usd = 0.0
    for r in rows:
        for j in judges:
            v = j.judge_claim(r["claim"], r["passages"].split("\n\n") if r["passages"] else [])
            r[f"judge_{j.info.family}"] = v.verdict
            usd += v.usd
    OUT.write_text("", encoding="utf-8")
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["case_id"])
        w.writeheader()
        w.writerows(rows)
    summary = {"rejected_claims": len(rows), "in_answers_lost_under_v1": sum(r["lost_v1_correct"] for r in rows),
               "judge_usd": round(usd, 6), "judges": {}}
    for j in judges:
        col = f"judge_{j.info.family}"
        summary["judges"][col] = {
            "independence": independence(GATE, j.info), "model": j.info.model,
            "supported": sum(r[col] == "supported" for r in rows),
            "supported_in_lost_answers": sum(r[col] == "supported" for r in rows if r["lost_v1_correct"]),
            "of": len(rows)}
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), f"-> {OUT}")


if __name__ == "__main__":
    main()
