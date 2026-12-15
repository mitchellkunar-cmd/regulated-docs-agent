"""Which questions selective escalation would send to a stronger model (no model calls).

    python scripts/routing_triggers.py                   # from the A run of repeat 0 in the ledger

Computes the escalation triggers of rdagent/answer/routing.py from a recorded run of the default
answerer (configuration A: lexical verification, no second pass):

    declined             the answer declined, or the model reported no support
    verification_failed  the verifier dropped at least one of the model's claims
    conflicting          the model reported the documents conflict
    ambiguous            the model reported more than one reading
    multi_doc            the question compares documents it names (deterministic plan)
    conditions           the question turns on a condition or exception word
    retrieval_failed     the follow-up search ran (the first evidence was reported partial)

No trigger reads the model's own confidence. Writes results/bench/routing_triggers.json with the
escalated set, and a fixed-seed sample of the rest for estimating "strong model on everything".
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from rdagent.answer.requirements import plan
from rdagent.answer.routing import _CONDITION_WORDS
from rdagent.evals.runner import RUNS

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "results" / "bench" / "pipeline_compare" / "phase4.json"
OUT = ROOT / "results" / "bench" / "routing_triggers.json"
SAMPLE = 12


def triggers(row: dict, trace: dict) -> list[str]:
    spans = {s["name"]: s["attributes"] for s in trace["spans"]}
    gen, ver, ret = spans.get("generate", {}), spans.get("verify", {}), spans.get("retrieve", {})
    support = (gen.get("raw") or {}).get("support")
    fired = []
    if row["abstained"] or support == "unsupported":
        fired.append("declined")
    if ver.get("dropped"):
        fired.append("verification_failed")
    if support == "conflicting":
        fired.append("conflicting")
    if support == "ambiguous":
        fired.append("ambiguous")
    routed = ret.get("routed_documents") or []
    if isinstance(routed, str):
        routed = json.loads(routed.replace("'", '"'))
    if plan(row["question"], sorted(routed)).required_documents:
        fired.append("multi_doc")
    if _CONDITION_WORDS.search(row["question"]):
        fired.append("conditions")
    gen_events = [e for s in trace["spans"] if s["name"] == "generate" for e in s.get("events", [])]
    if any(e["name"] == "follow_up" for e in gen_events):
        fired.append("retrieval_failed")
    return fired


def main() -> None:
    entries = [e for e in json.loads(LEDGER.read_text(encoding="utf-8"))
               if e["config"] == "A" and e["mode"] == "live" and e["repeat"] == 0]
    per_case, counts, by_domain = {}, Counter(), {}
    for e in entries:
        rows = {json.loads(x)["case_id"]: json.loads(x)
                for x in (RUNS / e["run"] / "cases.jsonl").read_text(encoding="utf-8").splitlines() if x}
        for t in map(json.loads, (RUNS / e["run"] / "traces.jsonl").read_text(encoding="utf-8").splitlines()):
            row = rows[t["case_id"]]
            f = triggers(row, t)
            per_case[t["case_id"]] = {"triggers": f, "correct": row["scores"]["answer_correct"],
                                      "answerable": row["answerable"], "domain": e["domain"], "split": e["split"]}
            by_domain[t["case_id"]] = e["domain"]
            counts.update(f)
    escalated = sorted(c for c, v in per_case.items() if v["triggers"])
    rest = sorted(c for c in per_case if c not in escalated)
    sample = sorted(random.Random(2026).sample(rest, min(SAMPLE, len(rest))))
    wrong = [c for c, v in per_case.items() if not v["correct"]]
    report = {"source_runs": [e["run"] for e in entries], "questions": len(per_case),
              "trigger_counts": dict(counts), "escalated": escalated, "escalated_n": len(escalated),
              "not_escalated_sample": sample,
              "wrong_in_A": sorted(wrong), "wrong_and_escalated": sorted(set(wrong) & set(escalated)),
              "per_case": per_case}
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(escalated)}/{len(per_case)} escalated; triggers {dict(counts)}")
    print(f"A wrong {len(wrong)}: escalated {len(report['wrong_and_escalated'])} {report['wrong_and_escalated']}")
    print(f"sample of the rest: {sample}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
