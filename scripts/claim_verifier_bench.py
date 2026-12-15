"""Compare claim verifiers on the constructed claim benchmark (evals/claims/claims.jsonl).

    python scripts/claim_verifier_bench.py                 # lexical, NLI, hybrid (local, free)
    python scripts/claim_verifier_bench.py --llm claude-haiku-5-5 --spend-cap 0.5   # adds the LLM verifier

The NLI threshold is chosen on the calibration half only: the lowest threshold at which at most
--target of calibration unsupported claims are accepted. Metrics are then reported on the evaluation
half, and on both halves for reference. LLM verdicts are cached in results/bench/claim_llm_cache.jsonl
(keyed by claim id and prompt hash), so a rerun doesn't pay twice.

Writes results/bench/claim_verifiers.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from rdagent.answer.semantic import (
    LLM_SCHEMA,
    LLM_SYSTEM,
    LexicalVerifier,
    LLMVerifier,
    NLIVerifier,
    hard_checks,
    labeled_evidence,
)
from rdagent.answer.verify import evidence_text
from rdagent.ingest import load_passages
from rdagent.metadata import load_metadata

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "evals" / "claims" / "claims.jsonl"
OUT = ROOT / "results" / "bench" / "claim_verifiers.json"
CACHE = ROOT / "results" / "bench" / "claim_llm_cache.jsonl"
THRESHOLDS = [round(x / 100, 2) for x in range(5, 100, 5)] + [0.97, 0.98, 0.99]


def metrics(items: list[dict], accepted: dict[str, bool]) -> dict:
    sup = [i for i in items if i["label"] == "supported"]
    uns = [i for i in items if i["label"] == "unsupported"]
    ua = sum(accepted[i["id"]] for i in uns)
    sr = sum(not accepted[i["id"]] for i in sup)
    by_type = defaultdict(lambda: [0, 0])
    for i in items:
        wrong = accepted[i["id"]] if i["label"] == "unsupported" else not accepted[i["id"]]
        by_type[f"{i['label']}/{i['type']}"][0] += wrong
        by_type[f"{i['label']}/{i['type']}"][1] += 1
    return {
        "unsupported_accepted": f"{ua}/{len(uns)}", "unsupported_acceptance_rate": round(ua / len(uns), 4) if uns else None,
        "supported_rejected": f"{sr}/{len(sup)}", "supported_rejection_rate": round(sr / len(sup), 4) if sup else None,
        "errors_by_type": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_type.items())},
    }


def latency(values: list[float]) -> dict:
    if not values:
        return {}
    s = sorted(values)
    return {"p50_ms": round(statistics.median(s), 1), "p95_ms": round(s[int(0.95 * (len(s) - 1))], 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", help="model id for the LLM verifier (paid)")
    ap.add_argument("--spend-cap", type=float)
    ap.add_argument("--windows", type=lambda x: [int(v) for v in x.split(",")], default=[1, 2, 3])
    ap.add_argument("--split", choices=["hash", "group"], default="hash",
                    help="hash: items' own ids (E18); group: by source passage (E21)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--target", type=float, default=0.05, help="max unsupported acceptance on calibration")
    args = ap.parse_args()

    items = [json.loads(line) for line in CLAIMS.read_text(encoding="utf-8").splitlines() if line.strip()]
    passages = {**load_passages("fda_manufacturing"), **load_passages("insurance")}
    meta = {**load_metadata("fda_manufacturing"), **load_metadata("insurance")}

    def premise(pid: str) -> str:
        p = passages[pid]
        m = meta.get(p.doc_id)
        return labeled_evidence(p, m.title if m else None)

    # Every verifier sees the same premise: document and section heading, then the passage text.
    # "lexical-deployed" is the checker as the answerer runs it (passage title only, no document name).
    ev = {i["id"]: [premise(i["passage_id"])] for i in items}
    ev_deployed = {i["id"]: [evidence_text(passages[i["passage_id"]])] for i in items}
    if args.split == "group":
        # every item from one source passage in the same half (E21: the hash split put items made
        # from the same passage, and the same sentence, in both halves)
        for i in items:
            h = int(hashlib.sha256(i["passage_id"].encode()).hexdigest(), 16)
            i["half"] = "calibration" if h % 2 == 0 else "evaluation"
    cal = [i for i in items if i["half"] == "calibration"]
    evl = [i for i in items if i["half"] == "evaluation"]
    report: dict = {"items": len(items), "calibration": len(cal), "evaluation": len(evl),
                    "supported": sum(i["label"] == "supported" for i in items),
                    "unsupported": sum(i["label"] == "unsupported" for i in items), "verifiers": {}}

    lex = LexicalVerifier()
    lex_v = {i["id"]: lex.check(i["claim"], ev[i["id"]]) for i in items}
    lex_dep = {i["id"]: lex.check(i["claim"], ev_deployed[i["id"]]).supported for i in items}
    hard = {i["id"]: not hard_checks(i["claim"], ev[i["id"]]) for i in items}

    # window size and threshold from the calibration half only
    def best(curve: list[dict], key: str) -> dict:
        ok = [c for c in curve if c[key + "_ua"] <= args.target]
        return min(ok, key=lambda c: (c[key + "_sr"], c["threshold"])) if ok else curve[-1]

    model = NLIVerifier().model
    runs = {}
    for size in args.windows:
        nli = NLIVerifier(model, window=size)
        nli.check("warm up", ["warm up"])
        nv = {i["id"]: nli.check(i["claim"], ev[i["id"]]) for i in items}
        curve = []
        for t in THRESHOLDS:
            acc = {k: v.score >= t for k, v in nv.items()}
            m, mh = metrics(cal, acc), metrics(cal, {k: acc[k] and hard[k] for k in acc})
            curve.append({"threshold": t, "nli_ua": m["unsupported_acceptance_rate"],
                          "nli_sr": m["supported_rejection_rate"], "hybrid_ua": mh["unsupported_acceptance_rate"],
                          "hybrid_sr": mh["supported_rejection_rate"]})
        runs[size] = (nv, curve, best(curve, "nli"), best(curve, "hybrid"))
        print(f"  window {size}: nli {runs[size][2]}  hybrid {runs[size][3]}", file=sys.stderr)
    w_nli = min(runs, key=lambda k: (runs[k][2]["nli_sr"], runs[k][2]["nli_ua"]))
    w_hyb = min(runs, key=lambda k: (runs[k][3]["hybrid_sr"], runs[k][3]["hybrid_ua"]))
    nli_v, t_nli = runs[w_nli][0], runs[w_nli][2]["threshold"]
    hyb_v, t_hyb = runs[w_hyb][0], runs[w_hyb][3]["threshold"]
    report["calibration_curves"] = {str(k): v[1] for k, v in runs.items()}
    report["thresholds"] = {"nli": {"window": w_nli, "threshold": t_nli}, "hybrid": {"window": w_hyb, "threshold": t_hyb},
                            "rule": f"on the calibration half: window size and threshold with the lowest supported "
                                    f"rejection among those accepting <= {args.target:.0%} of unsupported claims"}

    decisions = {
        "lexical-deployed": (lex_dep, [v.latency_ms for v in lex_v.values()], 0.0),
        "lexical": ({k: v.supported for k, v in lex_v.items()}, [v.latency_ms for v in lex_v.values()], 0.0),
        "nli": ({k: v.score >= t_nli for k, v in nli_v.items()}, [v.latency_ms for v in nli_v.values()], 0.0),
        "hybrid": ({k: hyb_v[k].score >= t_hyb and hard[k] for k in hyb_v},
                   [hyb_v[k].latency_ms + lex_v[k].latency_ms for k in hyb_v], 0.0),
    }
    if args.llm:
        from rdagent.answer.providers import provider_from_name

        prompt_sha = hashlib.sha256((LLM_SYSTEM + json.dumps(LLM_SCHEMA)).encode()).hexdigest()[:12]
        cache = {}
        if CACHE.exists():
            for line in CACHE.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                cache[(r["id"], r["prompt"], r["model"])] = r
        llm = LLMVerifier(provider_from_name(args.llm, spend_cap_usd=args.spend_cap, effort="low"))
        out, lat, usd = {}, [], 0.0
        with CACHE.open("a", encoding="utf-8") as f:
            for n, i in enumerate(items):
                key = (i["id"], prompt_sha, args.llm)
                if key not in cache:
                    v = llm.check(i["claim"], ev[i["id"]])
                    cache[key] = {"id": i["id"], "prompt": prompt_sha, "model": args.llm, "verdict": v.label,
                                  "supported": v.supported, "reason": v.reason, "latency_ms": v.latency_ms, "usd": v.usd}
                    f.write(json.dumps(cache[key]) + "\n")
                    f.flush()
                    if v.reason.startswith("verifier error"):
                        print(f"  {i['id']}: {v.reason}", file=sys.stderr)
                r = cache[key]
                out[i["id"]] = r["supported"]
                lat.append(r["latency_ms"])
                usd += r["usd"]
                if n % 50 == 0:
                    print(f"  llm {n}/{len(items)}  ${usd:.4f}", file=sys.stderr)
        decisions["llm"] = (out, lat, usd)
        report["llm"] = {"model": args.llm, "effort": "low", "prompt_sha": prompt_sha,
                         "errors": sum(cache[(i["id"], prompt_sha, args.llm)]["reason"].startswith("verifier error")
                                       for i in items)}

    for name, (acc, lat, usd) in decisions.items():
        report["verifiers"][name] = {
            "evaluation": metrics(evl, acc), "calibration": metrics(cal, acc), "all": metrics(items, acc),
            "latency": latency(lat), "usd_total": round(usd, 6),
            "usd_per_claim": round(usd / len(items), 6) if usd else 0.0,
        }
    report["split"] = args.split
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    scores = args.out.with_name(args.out.stem + "_items.jsonl")
    with scores.open("w", encoding="utf-8") as f:
        for i in items:
            row = {"id": i["id"], "half": i["half"], "label": i["label"], "type": i["type"],
                   "lexical": lex_v[i["id"]].supported, "lexical_deployed": lex_dep[i["id"]], "hard": hard[i["id"]],
                   **{f"nli_w{w}": round(runs[w][0][i["id"]].score, 5) for w in runs}}
            if "llm" in decisions:
                row["llm"] = decisions["llm"][0][i["id"]]
            f.write(json.dumps(row) + "\n")
    print(f"{len(items)} claims ({report['supported']} supported, {report['unsupported']} unsupported); "
          f"nli window {w_nli} threshold {t_nli}; hybrid window {w_hyb} threshold {t_hyb}")
    for name, r in report["verifiers"].items():
        e = r["evaluation"]
        print(f"{name:16s} eval: unsupported accepted {e['unsupported_accepted']:>7s}  supported rejected "
              f"{e['supported_rejected']:>6s}   all: UA {r['all']['unsupported_accepted']:>7s} SR "
              f"{r['all']['supported_rejected']:>6s}  {r['latency']}  ${r['usd_total']}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
