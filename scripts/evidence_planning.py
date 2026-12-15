"""P4: which evidence the grounded answerer would see under each planning strategy (no model calls).

    python scripts/evidence_planning.py

For each question in dev, the adversarial cases and the sufficiency development cases (both domains),
build the evidence the grounded answerer would receive (its own 8-passage budget and selection) from:

    global            the hybrid retriever as deployed (E15 configuration)
    per-document      rdagent/systems/planning.py PerDocumentRetrieval
    per-requirement   PerRequirementRetrieval
    per-req+follow-up PerRequirementRetrieval with one bounded follow-up

and measure, on answerable questions, at the provision and fact level rather than document presence:

    gold passages in the evidence (provision recall), questions with every gold passage
    required facts whose text appears in some evidence passage (fact recall), questions with every fact
    questions whose evidence covers every gold document (multi-document completeness)

The held-out test split is not used. Results: results/bench/evidence_planning.json.
"""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from pathlib import Path

from rdagent.answer.providers import ScriptedProvider
from rdagent.evals.dataset import EVALS, load_eval_set, load_splits, normalize, subset
from rdagent.evals.trace import Tracer
from rdagent.systems import build_system
from rdagent.systems.planning import PerDocumentRetrieval, PerRequirementRetrieval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "bench" / "evidence_planning.json"
DOMAINS = ("fda_manufacturing", "insurance")
HYBRID_OPTIONS = {"retriever": {"windows": {"context": "title"}}}


def sufficiency_set(domain: str):
    spec = importlib.util.spec_from_file_location("sufficiency_eval", ROOT / "scripts" / "sufficiency_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load(domain)[0]


def sets(domain: str):
    yield "dev", subset(load_eval_set(domain), "dev", load_splits())
    yield "adversarial", load_eval_set(domain, root=EVALS / "adversarial")
    yield "sufficiency", sufficiency_set(domain)


def strategies(domain: str):
    hybrid = build_system("hybrid", domain, HYBRID_OPTIONS)
    return {"global": hybrid, "per-document": PerDocumentRetrieval(hybrid),
            "per-requirement": PerRequirementRetrieval(hybrid),
            "per-req+follow-up": PerRequirementRetrieval(hybrid, follow_up=True)}


def measure(case, evidence) -> dict:
    ids = {p.passage_id for p in evidence}
    gold = [c.passage_id for c in case.gold_citations]
    text = " \n ".join(normalize(p.text) for p in evidence)
    facts = [f for f in case.required_facts if normalize(f) in text]
    gold_docs = {c.doc_id for c in case.gold_citations}
    return {"gold": len(gold), "gold_found": sum(g in ids for g in gold), "facts": len(case.required_facts),
            "facts_found": len(facts), "docs": len(gold_docs),
            "docs_found": len(gold_docs & {p.doc_id for p in evidence}), "evidence": len(evidence)}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "questions": n,
        "provision_recall": f"{sum(r['gold_found'] for r in rows)}/{sum(r['gold'] for r in rows)}",
        "all_gold_passages": f"{sum(r['gold_found'] == r['gold'] for r in rows)}/{n}",
        "fact_recall": f"{sum(r['facts_found'] for r in rows)}/{sum(r['facts'] for r in rows)}",
        "all_facts": f"{sum(r['facts_found'] == r['facts'] for r in rows)}/{n}",
        "all_gold_documents": f"{sum(r['docs_found'] == r['docs'] for r in rows)}/{n}",
        "mean_evidence": round(sum(r["evidence"] for r in rows) / max(1, n), 2),
    }


def main() -> None:
    per: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    changes: dict[str, list[dict]] = defaultdict(list)
    for domain in DOMAINS:
        answerer = build_system("hybrid(ctx-title)+grounded", domain,
                                {**HYBRID_OPTIONS, "provider": ScriptedProvider([])}).answerer
        strat = strategies(domain)
        for split, es in sets(domain):
            for case in es.cases:
                if not case.answerable:
                    continue
                results = {}
                for name, retriever in strat.items():
                    ev = answerer.evidence(retriever.retrieval(case.question, Tracer(case.id)))
                    m = measure(case, ev)
                    results[name] = m
                    for subset_name in ("all", split, *(["multi_doc"] if m["docs"] >= 2 else [])):
                        per[name][subset_name].append(m)
                base = results["global"]
                for name, m in results.items():
                    if name != "global" and (m["facts_found"], m["gold_found"]) != (base["facts_found"], base["gold_found"]):
                        changes[name].append({"case": case.id, "split": split,
                                              "facts": f"{base['facts_found']}->{m['facts_found']}/{m['facts']}",
                                              "gold": f"{base['gold_found']}->{m['gold_found']}/{m['gold']}"})
    report = {"strategies": {n: {s: summarize(rows) for s, rows in subsets.items()} for n, subsets in per.items()},
              "changes_vs_global": changes}
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for n, subsets in report["strategies"].items():
        for s in ("all", "multi_doc", "dev", "adversarial", "sufficiency"):
            if s in subsets:
                r = subsets[s]
                print(f"{n:18s} {s:12s} q={r['questions']:<3d} provisions {r['provision_recall']:>7s} "
                      f"all-gold {r['all_gold_passages']:>6s} facts {r['fact_recall']:>7s} all-facts {r['all_facts']:>6s} "
                      f"all-docs {r['all_gold_documents']:>6s} ev {r['mean_evidence']}")
    for n, ch in changes.items():
        better = sum(int(c["facts"].split("->")[1].split("/")[0]) > int(c["facts"].split("->")[0]) for c in ch)
        worse = sum(int(c["facts"].split("->")[1].split("/")[0]) < int(c["facts"].split("->")[0]) for c in ch)
        print(f"{n}: {len(ch)} questions changed vs global; facts up {better}, down {worse}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
