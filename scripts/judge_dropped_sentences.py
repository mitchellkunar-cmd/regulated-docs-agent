"""Judge the free-text answer sentences the lexical sentence check drops, with the LLM claim verifier.

    python scripts/judge_dropped_sentences.py --spend-cap 0.5

For the frozen E15 grounded dev runs, the free-text answer is split into sentences and each is checked
against the verified claims and cited passages (grounded.checked_sentences, with cited-section
references ignored). The dropped sentences are then given to the LLM verifier (semantic.py) with the
same support text. The result estimates how many drops are valid paraphrases (the lexical check is
too strict) and how many are statements no claim or cited passage supports (the check is needed).
The LLM verifier is an estimate, not ground truth: its error rates on the claim benchmark are in
docs/CLAIM_VERIFICATION.md. Writes results/bench/dropped_sentences_judged.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from rdagent.answer.grounded import checked_sentences
from rdagent.answer.providers import provider_from_name
from rdagent.answer.semantic import LLMVerifier, labeled_evidence
from rdagent.ingest import load_passages
from rdagent.metadata import load_metadata

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results" / "frozen" / "2026-12-15"
RUNS = ["20261215T021710Z-hybrid(ctx-title)+grounded-fda_manufacturing-dev-a9c6d9",
        "20261215T022020Z-hybrid(ctx-title)+grounded-insurance-dev-d76f11"]
OUT = ROOT / "results" / "bench" / "dropped_sentences_judged.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--spend-cap", type=float, required=True)
    args = ap.parse_args()
    passages = {**load_passages("fda_manufacturing"), **load_passages("insurance")}
    meta = {**load_metadata("fda_manufacturing"), **load_metadata("insurance")}
    llm = LLMVerifier(provider_from_name(args.model, spend_cap_usd=args.spend_cap, effort="low"))
    report, totals = [], Counter()
    for run in RUNS:
        for line in (FROZEN / run / "cases.jsonl").read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            if c["abstained"] or not c["claims"]:
                continue
            free = (c["answer"] or "").split("\n\nNot established by these documents:")[0].split("\n\nEvidence:")[0]
            cited = list(dict.fromkeys(x for cl in c["claims"] for x in cl["citations"] if x in passages))
            support = [cl["text"] for cl in c["claims"]] + [
                labeled_evidence(passages[x], meta[passages[x].doc_id].title if passages[x].doc_id in meta else None)
                for x in cited]
            sections = {passages[x].section for x in cited}
            _kept_plain, dropped_plain = checked_sentences(free, support)
            kept, dropped = checked_sentences(free, support, sections)
            totals["sentences"] += len(kept) + len(dropped)
            totals["dropped_without_section_rule"] += len(dropped_plain)
            totals["dropped"] += len(dropped)
            for s in dropped:
                v = llm.check(s, support)
                totals[f"llm:{v.label}"] += 1
                totals["usd_x1e6"] += round(v.usd * 1e6)
                report.append({"run": run, "case": c["case_id"], "sentence": s, "llm": v.label, "reason": v.reason})
    totals["usd"] = totals.pop("usd_x1e6") / 1e6
    OUT.write_text(json.dumps({"totals": dict(totals), "sentences": report}, indent=2), encoding="utf-8")
    print(json.dumps(dict(totals), indent=2))
    for r in report:
        print(f"  {r['case']} [{r['llm']}] {r['sentence'][:140]}")


if __name__ == "__main__":
    main()
