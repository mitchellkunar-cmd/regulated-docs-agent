"""Retrieval ablations on the DEV split, with counts, multi-document coverage and per-question changes.

    python scripts/retrieval_experiments.py GROUP [--domain insurance] [--out results/experiments]

A group is a reference system plus variants (defined below). Each variant runs through the normal
harness (results/runs/ and an audit-ledger entry) with the deterministic evidence answerer, so
retrieval changes are judged both on retrieval metrics and on downstream answers. The test split is
never run here.

Reported per variant: answer accuracy, recall@1/3/5/10 (section), document recall@5, MRR,
multi-document coverage (the share of a multi-document question's gold documents found in the top 5,
and in the answer's citations), false answers on unanswerable questions, the unsupported-claim rate,
median retrieval time, and the questions gained and lost against the reference.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from rdagent.evals.dataset import load_eval_set, load_splits, subset
from rdagent.evals.runner import run_eval
from rdagent.systems import build_system

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("fda_manufacturing", "insurance")


def v(label: str, retriever: str, **opts) -> tuple[str, str, dict]:
    return label, f"{retriever}({label})+evidence" if label != "baseline" else f"{retriever}+evidence", (
        {"retriever": opts} if opts else {})


GROUPS: dict[str, list[tuple[str, str, dict]]] = {
    # Selection switches on structured retrieval (the best retriever on held-out data).
    "structured": [
        v("baseline", "structured"),
        v("prefilter", "structured", prefilter=True),
        v("cap-off", "structured", max_per_doc=None),
        v("cap-2", "structured", max_per_doc=2),
        v("cap-4", "structured", max_per_doc=4),
        v("cap-dynamic", "structured", max_per_doc="dynamic"),
        v("allocate-2", "structured", allocate=2),
        v("allocate-3", "structured", allocate=3),
        v("neighbors-1", "structured", neighbors=1),
        v("neighbors-2", "structured", neighbors=2),
    ],
    # Fusion-stage switches on hybrid retrieval.
    "hybrid": [
        v("baseline", "hybrid"),
        v("dedupe-off", "hybrid", dedupe="off"),
        v("dedupe-same-doc", "hybrid", dedupe="same-doc"),
        v("dedupe-applicability", "hybrid", dedupe="applicability"),
        v("prefilter-vector", "hybrid", vector_prefilter="vector"),
        v("prefilter-both", "hybrid", vector_prefilter="both"),
        v("prefilter-boost", "hybrid", vector_prefilter="boost"),
        v("cap-off", "hybrid", max_per_doc=None),
        v("cap-dynamic", "hybrid", max_per_doc="dynamic"),
        v("allocate-2", "hybrid", allocate=2),
        v("neighbors-1", "hybrid", neighbors=1),
    ],
    # Embedding models: vector-only isolates embedding quality; hybrid shows the downstream effect.
    # Same windows (160/120, heading context) for every model. Run incrementally with --only.
    "embedders": [
        v("baseline", "vector"),
        v("bge-small-i", "vector", embedder="bge-small-i"),
        v("bge-base", "vector", embedder="bge-base"),
        v("bge-base-i", "vector", embedder="bge-base-i"),
        v("bge-large", "vector", embedder="bge-large"),
        v("bge-large-i", "vector", embedder="bge-large-i"),
        v("e5-large", "vector", embedder="e5-large"),
    ],
    "embedders-hybrid": [
        v("baseline", "hybrid"),
        v("bge-small-i", "hybrid", embedder="bge-small-i"),
        v("bge-base", "hybrid", embedder="bge-base"),
        v("bge-base-i", "hybrid", embedder="bge-base-i"),
        v("bge-large", "hybrid", embedder="bge-large"),
        v("bge-large-i", "hybrid", embedder="bge-large-i"),
        v("e5-large", "hybrid", embedder="e5-large"),
        # The same models with the title context (E9's winner), compared against chunking-hybrid's ctx-title.
        v("bge-small-title", "hybrid", windows={"context": "title"}),
        v("bge-base-title", "hybrid", embedder="bge-base", windows={"context": "title"}),
    ],
    # Chunking and contextualization, isolated on vector-only retrieval, then confirmed in hybrid.
    "chunking": [
        v("baseline", "vector"),
        v("w80-s60", "vector", windows={"window": 80, "stride": 60}),
        v("w120-s60", "vector", windows={"window": 120, "stride": 60}),
        v("w256-s192", "vector", windows={"window": 256, "stride": 192}),
        v("w320-s240", "vector", windows={"window": 320, "stride": 240}),
        v("w160-s80", "vector", windows={"window": 160, "stride": 80}),
        v("top2", "vector", aggregate="top2"),
        v("ctx-title", "vector", windows={"context": "title"}),
        v("ctx-title-meta", "vector", windows={"context": "title+meta"}),
        v("ctx-heading-defs", "vector", windows={"context": "heading+defs"}),
        v("ctx-title-defs", "vector", windows={"context": "title+defs"}),
    ],
    # The vector-only winners, confirmed downstream in hybrid, alone and with the boost prefilter.
    "chunking-hybrid": [
        v("baseline", "hybrid"),
        v("ctx-title", "hybrid", windows={"context": "title"}),
        v("ctx-title-defs", "hybrid", windows={"context": "title+defs"}),
        v("w120-s60", "hybrid", windows={"window": 120, "stride": 60}),
        v("boost", "hybrid", vector_prefilter="boost"),
        v("ctx-title-boost", "hybrid", windows={"context": "title"}, vector_prefilter="boost"),
    ],
}


def gold(domain: str) -> dict[str, dict]:
    return {c.id: {"docs": {g.doc_id for g in c.gold_citations}, "category": c.category.value,
                   "answerable": c.answerable} for c in load_eval_set(domain).cases}


def run(system_name: str, options: dict, domain: str) -> tuple[str, dict, dict]:
    system = build_system(system_name, domain, json.loads(json.dumps(options)))
    es = subset(load_eval_set(domain), "dev", load_splits())
    result = run_eval(system, es, split="dev")
    rows = {json.loads(x)["case_id"]: json.loads(x)
            for x in (Path(result.run_dir) / "cases.jsonl").read_text(encoding="utf-8").splitlines() if x}
    return result.run_dir.name, result.summary["overall"], rows


def multi_cov(rows: dict, g: dict) -> tuple[float, float, int]:
    """Mean share of gold documents in the top 5, and in the citations, over multi-document cases."""
    ids = [i for i in rows if g[i]["category"] == "multi_doc" and g[i]["answerable"]]
    if not ids:
        return float("nan"), float("nan"), 0
    top5 = [len(g[i]["docs"] & {r.split("#")[0] for r in rows[i]["retrieved"][:5]}) / len(g[i]["docs"]) for i in ids]
    cited = [len(g[i]["docs"] & {r.split("#")[0] for r in rows[i]["citations"]}) / len(g[i]["docs"]) for i in ids]
    return sum(top5) / len(ids), sum(cited) / len(ids), len(ids)


def pct(x: float | None) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{100 * x:.1f}"


HEADER = ("| variant | answer | R@1 | R@3 | R@5 | R@10 | doc R@5 | MRR | multi docs@5 | multi cited | "
          "false ans | unsupported | retrieve p50 ms | vs baseline |")


def row(label: str, o: dict, rows: dict, ref: dict | None, g: dict) -> str:
    top5, cited, n_multi = multi_cov(rows, g)
    ok = {i: r["scores"]["answer_correct"] for i, r in rows.items()}
    change = ""
    if ref is not None:
        better = sorted(i for i in ok if ok[i] and not ref[i]["scores"]["answer_correct"])
        worse = sorted(i for i in ok if not ok[i] and ref[i]["scores"]["answer_correct"])
        change = f"+{len(better)} {' '.join(better)} / -{len(worse)} {' '.join(worse)}"
    return (f"| {label} | {o['answer_correct_n']}/{o['n']} | {pct(o['recall_at_1'])} | {pct(o['recall_at_3'])} | "
            f"{pct(o['recall_at_5'])} | {pct(o['recall_at_10'])} | {pct(o['doc_recall_at_5'])} | {o['mrr']:.3f} | "
            f"{pct(top5)} (n={n_multi}) | {pct(cited)} | {o['false_answers']}/{o['n_unanswerable']} | "
            f"{pct(o['unsupported_claim_rate'])} | {o['p50_retrieve_s'] * 1000:.1f} | {change} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=sorted(GROUPS))
    ap.add_argument("--domain", default="all", choices=["all", *DOMAINS])
    ap.add_argument("--only", nargs="*", help="labels to run (the baseline always runs)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "experiments")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    variants = GROUPS[args.group]
    if args.only:
        variants = [x for x in variants if x[0] == "baseline" or x[0] in args.only]
    for domain in DOMAINS if args.domain == "all" else (args.domain,):
        g = gold(domain)
        lines = [f"## {args.group} — {domain} (dev)", "", HEADER, "|" + "---|" * 14]
        ref = None
        runs = []
        for label, name, opts in variants:
            run_id, o, rows = run(name, opts, domain)
            if ref is None:
                ref = rows
                lines.append(row(label, o, rows, None, g))
            else:
                lines.append(row(label, o, rows, ref, g))
            runs.append(f"- {label}: `{name}` {json.dumps(opts) if opts else ''} — run {run_id}")
            print(lines[-1], flush=True)
        text = "\n".join(lines + ["", *runs, ""])
        stem = args.group + (f"__only-{'-'.join(args.only)}" if args.only else "")
        (args.out / f"{stem}__{domain}.md").write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
