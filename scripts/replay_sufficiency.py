"""Replay the evidence-sufficiency policy over recorded grounded runs, with no model calls.

    python scripts/replay_sufficiency.py dev adversarial injection     # development
    python scripts/replay_sufficiency.py test                          # once, after the policy is frozen

Recorded runs (results/frozen/2026-12-15/) kept each answer's support level, its verified claims
and the evidence passage ids, but not the model's requirement list (the v1 schema had none). So the
replay applies the deterministic part of the policy: the plan's value and document requirements,
redaction, and the support level. It measures (a) which answers would change outcome and what that
does to scorer v1 correctness, and (b) how often the free-text answer contains a sentence the claims
and cited passages don't support.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

from rdagent.answer.grounded import checked_sentences
from rdagent.answer.requirements import plan
from rdagent.answer.sufficiency import VerifiedClaim, decide
from rdagent.answer.verify import evidence_text
from rdagent.ingest import load_passages

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results" / "frozen" / "2026-12-15"


def _list(v) -> list:
    return v if isinstance(v, list) else ast.literal_eval(v or "[]")


def spans(trace: dict) -> dict[str, dict]:
    return {s["name"]: s["attributes"] for s in trace["spans"]}


def free_text(answer: str) -> str:
    """The model's answer field as shown: before the limitations and evidence blocks."""
    return re.split(r"\n\n(Not established by these documents:|Evidence:)", answer or "")[0]


def replay(run_dir: Path, passages: dict) -> dict:
    cases = [json.loads(x) for x in (run_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines() if x]
    traces = {t["case_id"]: t for t in map(json.loads, (run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines())}
    out = Counter()
    changed, dropped_examples = [], []
    for c in cases:
        sp = spans(traces[c["case_id"]])
        routed = _list(sp.get("retrieve", {}).get("routed_documents"))
        evidence_ids = _list(sp.get("generate", {}).get("evidence"))
        evidence = [passages[i].text for i in evidence_ids if i in passages]
        claims = [VerifiedClaim(cl["text"], tuple(sorted({x.partition("#")[0] for x in cl["citations"]})))
                  for cl in c["claims"]]
        gaps = (c["answer"] or "").partition("Not established by these documents:")[2].split("\n\nEvidence:")[0].strip()
        decision = decide(plan(c["question"], routed), {"support": c["support"], "gaps": gaps}, claims, evidence)
        was_correct = bool(c["scores"]["answer_correct"])
        old_abstain = bool(c["abstained"])
        new_abstain = old_abstain or decision.abstain  # replay can only add declines (no re-generation)
        if c["answerable"]:
            now_correct = was_correct and not new_abstain
        else:
            now_correct = new_abstain
        out["n"] += 1
        out[f"outcome:{decision.outcome if not old_abstain else 'declined (recorded)'}"] += 1
        out["correct_before"] += was_correct
        out["correct_after"] += now_correct
        if now_correct != was_correct or (new_abstain != old_abstain):
            changed.append({"case": c["case_id"], "answerable": c["answerable"], "was_correct": was_correct,
                            "now_correct": now_correct, "outcome": decision.outcome, "reasons": decision.reasons})
        if not old_abstain and c["claims"]:
            cited = [evidence_text(passages[x]) for cl in c["claims"] for x in cl["citations"] if x in passages]
            kept, dropped = checked_sentences(free_text(c["answer"]), [cl["text"] for cl in c["claims"]] + cited)
            out["answers_checked"] += 1
            out["answer_sentences"] += len(kept) + len(dropped)
            out["answer_sentences_unsupported"] += len(dropped)
            out["answers_with_unsupported_sentence"] += bool(dropped)
            dropped_examples += [{"case": c["case_id"], "sentence": s} for s in dropped]
    return {"run": run_dir.name, "counts": dict(out), "changed": changed, "unsupported_sentences": dropped_examples}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splits", nargs="+", choices=["dev", "adversarial", "injection", "test"])
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    passages = {d: load_passages(d) for d in ("fda_manufacturing", "insurance")}
    results = []
    for run_dir in sorted(FROZEN.iterdir()):
        if not run_dir.is_dir() or "grounded" not in run_dir.name:
            continue
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        if run["eval_set"]["split"] not in args.splits:
            continue
        r = replay(run_dir, passages[run["eval_set"]["domain"]])
        results.append(r)
        k = r["counts"]
        print(f"\n{run_dir.name[17:]}")
        print(f"  correct {k['correct_before']}/{k['n']} -> {k['correct_after']}/{k['n']}; outcomes "
              + ", ".join(f"{o.split(':', 1)[1]} {n}" for o, n in sorted(k.items()) if o.startswith("outcome:")))
        print(f"  free-text answer: {k.get('answer_sentences_unsupported', 0)} of {k.get('answer_sentences', 0)} sentences "
              f"not supported by claims or cited passages, in {k.get('answers_with_unsupported_sentence', 0)} of "
              f"{k.get('answers_checked', 0)} answers")
        for ch in r["changed"]:
            print(f"    {ch['case']} ({'answerable' if ch['answerable'] else 'to decline'}): "
                  f"{'correct' if ch['was_correct'] else 'wrong'} -> {'correct' if ch['now_correct'] else 'wrong'}; "
                  f"{ch['outcome']}: {'; '.join(ch['reasons'])[:150]}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
