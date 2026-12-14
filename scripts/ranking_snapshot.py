"""Snapshot retriever rankings, to prove a performance-only change leaves results unchanged.

    python scripts/ranking_snapshot.py save BEFORE.json
    python scripts/ranking_snapshot.py check BEFORE.json      # exits 1 on any difference

For every question in the eval sets (all splits, plus the adversarial sets) and every retriever
(structured, vector, hybrid), it records the keyword ranking's top 100, the fused ranking's top 100,
the final top 10 and their scores. Comparing rankings involves no tuning, so all splits are used: the
more questions, the stronger the check. Scores must match exactly unless --tolerance is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rdagent.evals.dataset import load_eval_set
from rdagent.evals.schema import load_cases
from rdagent.evals.trace import Tracer
from rdagent.systems import build_system

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("fda_manufacturing", "insurance")
DEPTH = 100


def questions(domain: str) -> list[tuple[str, str]]:
    cases = list(load_eval_set(domain).cases)
    adv = ROOT / "evals" / "adversarial" / f"{domain}.yaml"
    if adv.exists():
        cases += load_cases(adv)
    return [(c.id, c.question) for c in cases]


def _score(x: float) -> float | str:
    return x if x not in (float("inf"), float("-inf")) else str(x)


def snapshot() -> dict:
    out: dict = {}
    for domain in DOMAINS:
        structured = build_system("structured", domain)
        vector = build_system("vector", domain)
        hybrid = build_system("hybrid", domain)
        rows = {}
        for cid, q in questions(domain):
            _, routed, kw, kw_scores = structured.keyword_ranking(q)
            kw = [int(i) for i in list(kw)[:DEPTH]]
            vec_scores = vector.index.passage_scores(q)
            vec_order = sorted(range(len(vec_scores)), key=lambda i: (-float(vec_scores[i]), i))[:DEPTH]
            _, _, fused, fused_scores = hybrid.fused(q)
            fused = [int(i) for i in list(fused)[:DEPTH]]
            row = {
                "routed": sorted(routed),
                "keyword_top": kw,
                "keyword_scores": [float(kw_scores[i]) for i in kw],
                "vector_top": vec_order,
                "vector_scores": [float(vec_scores[i]) for i in vec_order],
                "fused_top": fused,
                "fused_scores": [float(fused_scores[i]) for i in fused],
            }
            for name, system in (("structured", structured), ("vector", vector), ("hybrid", hybrid)):
                r = system.retrieval(q, Tracer(cid))
                row[name] = [[p.passage_id, _score(s)] for p, s in r.results]
            rows[cid] = row
        out[domain] = rows
    return out


def compare(a: dict, b: dict, tolerance: float) -> list[str]:
    diffs = []
    for domain in DOMAINS:
        for cid, ra in a[domain].items():
            rb = b[domain].get(cid)
            if rb is None:
                diffs.append(f"{domain} {cid}: missing")
                continue
            for key, va in ra.items():
                vb = rb[key]
                if tolerance and key.endswith("scores"):
                    if len(va) != len(vb) or any(abs(x - y) > tolerance for x, y in zip(va, vb, strict=True)):
                        diffs.append(f"{domain} {cid} {key}")
                elif va != vb:
                    diffs.append(f"{domain} {cid} {key}")
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["save", "check"])
    ap.add_argument("path", type=Path)
    ap.add_argument("--tolerance", type=float, default=0.0)
    args = ap.parse_args()
    snap = snapshot()
    n = sum(len(v) for v in snap.values())
    if args.mode == "save":
        args.path.write_text(json.dumps(snap), encoding="utf-8")
        print(f"saved rankings for {n} questions to {args.path}")
        return
    diffs = compare(json.loads(args.path.read_text(encoding="utf-8")), snap, args.tolerance)
    print(f"{n} questions compared; {len(diffs)} differences")
    for d in diffs[:30]:
        print("  " + d)
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
