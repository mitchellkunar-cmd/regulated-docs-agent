"""P5: query rewriting, multi-query fusion, decomposition and selective reranking (FDA first;
insurance as a regression check). Retrieval only: no answering model is called.

    python scripts/fda_retrieval.py --spend-cap 0.85            # rewrites cost a little (Haiku 5.5)

Strategies (rdagent/systems/query_expansion.py, planning.py):

    global              the hybrid retriever as deployed (E15)
    rerank-all          cross-encoder rerank of the top 20 for every question (HybridRerank)
    selective-rerank    rerank only when keyword and vector rankings disagree on the first passage
    mq-rewrites         original query + model rewrites that keep every reference, number, negation, name
    mq-decomposed       original query + model sub-questions (requirement decomposition)
    mq-both             both
    per-requirement     deterministic clause decomposition (P4)

Measured on answerable questions of dev, the adversarial cases and the sufficiency development cases:
recall@5 of the ranking, and the evidence the grounded answerer would see (provision recall, fact
recall, gold-document completeness), as in scripts/evidence_planning.py. The test split is not used.
Only question text is sent to the model. Rewrites are cached (results/bench/query_rewrites.jsonl).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

from rdagent.answer.providers import ScriptedProvider, provider_from_name
from rdagent.evals.trace import Tracer
from rdagent.systems import build_system
from rdagent.systems.planning import PerRequirementRetrieval
from rdagent.systems.query_expansion import MultiQueryRetrieval, Rewriter, SelectiveRerank

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "bench" / "fda_retrieval.json"
CACHE = ROOT / "results" / "bench" / "query_rewrites.jsonl"
SPEND_FILE = ".cache/spend/phase-p4.json"

spec = importlib.util.spec_from_file_location("evidence_planning", ROOT / "scripts" / "evidence_planning.py")
ep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--spend-cap", type=float, required=True)
    args = ap.parse_args()
    provider = provider_from_name(args.model, effort="low", spend_cap_usd=args.spend_cap, spend_file=SPEND_FILE)
    rewriter = Rewriter(provider, args.model, CACHE)
    per: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    changes: dict[str, list[dict]] = defaultdict(list)
    dropped_total, fired = defaultdict(int), defaultdict(int)
    for domain in ep.DOMAINS:
        answerer = build_system("hybrid(ctx-title)+grounded", domain,
                                {**ep.HYBRID_OPTIONS, "provider": ScriptedProvider([])}).answerer
        hybrid = build_system("hybrid", domain, ep.HYBRID_OPTIONS)
        rerank = build_system("hybrid-rerank", domain, ep.HYBRID_OPTIONS)
        selective = SelectiveRerank(hybrid, rerank)
        strat = {"global": hybrid, "rerank-all": rerank, "selective-rerank": selective,
                 "mq-rewrites": MultiQueryRetrieval(hybrid, rewriter, "rewrites"),
                 "mq-decomposed": MultiQueryRetrieval(hybrid, rewriter, "subquestions"),
                 "mq-both": MultiQueryRetrieval(hybrid, rewriter, "both"),
                 "per-requirement": PerRequirementRetrieval(hybrid)}
        for split, es in ep.sets(domain):
            for case in es.cases:
                if not case.answerable:
                    continue
                gold = {c.passage_id for c in case.gold_citations}
                res = {}
                for name, retriever in strat.items():
                    r = retriever.retrieval(case.question, Tracer(case.id))
                    m = ep.measure(case, answerer.evidence(r))
                    m["r5"] = len(gold & {p.passage_id for p in r.passages[:5]})
                    res[name] = m
                    for s in (domain, f"{domain}:{split}", *([f"{domain}:multi_doc"] if m["docs"] >= 2 else [])):
                        per[name][s].append(m)
                    if isinstance(retriever, MultiQueryRetrieval):
                        dropped_total[name] += len(retriever.queries(case.question)[1])
                base = res["global"]
                for name, m in res.items():
                    if name != "global" and (m["facts_found"], m["gold_found"], m["r5"]) != (
                            base["facts_found"], base["gold_found"], base["r5"]):
                        changes[name].append({"case": case.id, "split": split,
                                              "facts": f"{base['facts_found']}->{m['facts_found']}/{m['facts']}",
                                              "evidence_gold": f"{base['gold_found']}->{m['gold_found']}/{m['gold']}",
                                              "recall@5": f"{base['r5']}->{m['r5']}/{m['gold']}"})
        fired[domain] = selective.fired
    report = {"model": args.model, "rewrite_usd": round(rewriter.usd, 6), "selective_rerank_fired": dict(fired),
              "rewrites_dropped_by_guard": dict(dropped_total), "strategies": {}, "changes_vs_global": changes}
    for name, subsets in per.items():
        report["strategies"][name] = {}
        for s, rows in subsets.items():
            report["strategies"][name][s] = {**ep.summarize(rows),
                                             "recall_at_5": f"{sum(r['r5'] for r in rows)}/{sum(r['gold'] for r in rows)}"}
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for s in ("fda_manufacturing", "fda_manufacturing:dev", "insurance"):
        print(f"--- {s}")
        for name in strat:
            r = report["strategies"][name][s]
            print(f"{name:17s} q={r['questions']:<3d} recall@5 {r['recall_at_5']:>6s} provisions {r['provision_recall']:>6s} "
                  f"facts {r['fact_recall']:>6s} all-facts {r['all_facts']:>6s} all-docs {r['all_gold_documents']:>6s}")
    for name, ch in changes.items():
        print(f"{name}: {len(ch)} changed: {[(c['case'], c['facts'], c['recall@5']) for c in ch]}")
    print(f"rewrites ${rewriter.usd:.4f}; guard dropped {dict(dropped_total)}; selective rerank fired {dict(fired)}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
