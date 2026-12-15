"""Scorer v2 calibration: score frozen dev runs with v2 beside their recorded v1 scores, write a sheet
for human labels, and (once labeled) measure agreement.

    python scripts/scorer_calibration.py                # writes evals/scorer_calibration/sheet.csv
    python scripts/scorer_calibration.py --agreement    # reads the human_correct column back

Sources are the frozen baseline's E15 grounded dev and adversarial runs (results/frozen/), read
only. The sheet holds every case where v1 and v2 disagree, every case v1 fails (where its false
rejections are), plus a fixed-seed sample of cases both pass, so agreement can't be inflated by labeling only the easy ones. The human columns start
empty: no agreement number exists until a person fills them. Test-split runs are not used.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from rdagent.answer.semantic import NLIVerifier, labeled_evidence
from rdagent.evals.dataset import EVALS, load_eval_set
from rdagent.evals.scoring_v2 import SCORER_VERSION, CaseScoreV2, score_case_v2
from rdagent.ingest import load_passages
from rdagent.metadata import load_metadata

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results" / "frozen" / "2026-12-15"
OUT_DIR = ROOT / "evals" / "scorer_calibration"
SHEET = OUT_DIR / "sheet.csv"
SCORES = ROOT / "results" / "bench" / "scorer_v2_dev.json"
AGREE_SAMPLE = 30
FIELDS = ["run", "split", "case_id", "answerable", "question", "gold_answer", "required_facts", "system_answer",
          "citations", "v1_correct", "v2_correct", "v2_reasons", "v2_facts", "human_correct", "human_notes"]


def runs() -> list[Path]:
    """Frozen grounded runs on dev and adversarial splits (the latest E15 configuration)."""
    out = []
    for manifest in sorted(FROZEN.glob("*/run.json")):
        run = json.loads(manifest.read_text(encoding="utf-8"))
        if run["eval_set"]["split"] in ("dev", "adversarial") and run["system"]["name"] == "hybrid(ctx-title)+grounded":
            out.append(manifest.parent)
    return out


def kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def agreement() -> None:
    rows = [r for r in csv.DictReader(SHEET.open(encoding="utf-8")) if r["human_correct"].strip()]
    if not rows:
        print("no human labels yet: fill human_correct (yes/no) in", SHEET)
        return
    human = [r["human_correct"].strip().lower() in ("yes", "y", "true", "1") for r in rows]
    for name in ("v1_correct", "v2_correct"):
        pred = [r[name] == "True" for r in rows]
        agree = sum(p == h for p, h in zip(pred, human, strict=True))
        fa = sum(p and not h for p, h in zip(pred, human, strict=True))
        fr = sum(h and not p for p, h in zip(pred, human, strict=True))
        print(f"{name}: agrees with humans on {agree}/{len(rows)}; kappa {kappa(pred, human)}; "
              f"accepts {fa} the human rejects; rejects {fr} the human accepts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agreement", action="store_true")
    ap.add_argument("--threshold", type=float, required=False)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--from-scores", action="store_true",
                    help="rebuild the sheet from results/bench/scorer_v2_dev.json instead of rescoring")
    args = ap.parse_args()
    if args.agreement:
        agreement()
        return
    cached = {}
    if args.from_scores:
        saved = json.loads(SCORES.read_text(encoding="utf-8"))
        cached = {(c["run"], c["case_id"]): c["v2"] for c in saved["cases"]}
        judge_cfg = saved["judge"]
    else:
        bench = json.loads((ROOT / "results/bench/claim_verifiers.json").read_text(encoding="utf-8"))
        cal = bench["thresholds"]["nli"]
        judge = NLIVerifier(threshold=args.threshold or cal["threshold"], window=args.window or cal["window"])
        judge_cfg = {"name": "nli", "threshold": judge.threshold, "window": judge.window}
    passages = {**load_passages("fda_manufacturing"), **load_passages("insurance")}
    meta = {**load_metadata("fda_manufacturing"), **load_metadata("insurance")}
    cases = {c.id: c for d in ("fda_manufacturing", "insurance")
             for root in (EVALS, EVALS / "adversarial") for c in load_eval_set(d, root).cases}

    def premise(pid: str) -> str:
        p = passages[pid]
        m = meta.get(p.doc_id)
        return labeled_evidence(p, m.title if m else None)

    rows, scored, totals = [], [], Counter()
    for run_dir in runs():
        split = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["eval_set"]["split"]
        for line in (run_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            case = cases.get(rec["case_id"])
            if case is None or rec.get("status") != "ok":
                continue
            v1 = bool(rec["scores"]["answer_correct"]) if case.answerable else bool(rec["scores"]["abstention_correct"])
            v2 = (CaseScoreV2(**cached[(run_dir.name, case.id)]) if cached
                  else score_case_v2(case, rec, passages, judge, premise))
            totals[(split, v1, v2.correct)] += 1
            scored.append({"run": run_dir.name, "case_id": case.id, "v1": v1, "v2": v2.to_dict()})
            rows.append({"run": run_dir.name, "split": split, "case_id": case.id,
                         "answerable": case.answerable, "question": case.question, "gold_answer": case.gold_answer,
                         "required_facts": " | ".join(case.required_facts), "system_answer": rec.get("answer") or "",
                         "citations": " ".join(rec.get("citations") or []), "v1_correct": v1,
                         "v2_correct": v2.correct, "v2_reasons": "; ".join(v2.reasons),
                         "v2_facts": "; ".join(f"{f['fact']}={f['how']}" for f in v2.facts),
                         "human_correct": "", "human_notes": ""})
    # every disagreement, every answer v1 fails (where its false rejections are), and a fixed-seed
    # sample of the answers both pass
    disagree = [r for r in rows if r["v1_correct"] != r["v2_correct"]]
    both_fail = [r for r in rows if not r["v1_correct"] and not r["v2_correct"]]
    agree = [r for r in rows if r["v1_correct"] and r["v2_correct"]]
    random.Random(20261215).shuffle(agree)
    sheet = disagree + both_fail + agree[:AGREE_SAMPLE]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if SHEET.exists() and any(r["human_correct"].strip() for r in csv.DictReader(SHEET.open(encoding="utf-8"))):
        raise SystemExit(f"{SHEET} already has human labels; not overwriting")
    with SHEET.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(sheet)
    SCORES.write_text(json.dumps({"scorer": SCORER_VERSION, "judge": judge_cfg, "runs": [r.name for r in runs()],
                                  "totals": {f"{k[0]}|v1={k[1]}|v2={k[2]}": n for k, n in sorted(totals.items())},
                                  "cases": scored}, indent=2), encoding="utf-8")
    print(f"{len(rows)} recorded answers scored; v1 and v2 disagree on {len(disagree)}")
    for k, n in sorted(totals.items()):
        print(f"  {k[0]:12s} v1={k[1]!s:5s} v2={k[2]!s:5s} {n}")
    print(f"sheet: {len(sheet)} rows ({len(disagree)} disagreements + {len(both_fail)} both-fail + "
          f"{min(AGREE_SAMPLE, len(agree))} both-pass) -> {SHEET}")


if __name__ == "__main__":
    main()
