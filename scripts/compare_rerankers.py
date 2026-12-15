"""Compare cross-encoder rerankers inside hybrid-rerank, on the DEV split only.

Runs the real HybridRerank.answer() and score_case() for each reranker, and once more with the
candidate reranker reading whole passages instead of 160-word windows. It prints recall@5 for each
domain and each half of the dev cases (sorted by id, alternating), strict answer accuracy, median
latency, and the cases that got better or worse. Nothing is written to results/ or the audit ledger,
and the held-out test split is never touched.

A candidate is adopted only if it beats the current reranker on both halves of the dev cases.

    python scripts/compare_rerankers.py jinaai/jina-reranker-v1-turbo-en

Needs the `semantic` extra. The candidate model downloads to RDA_MODEL_CACHE on first use.
"""

from __future__ import annotations

import statistics
import sys
import time

from fastembed.rerank.cross_encoder import TextCrossEncoder

from rdagent.evals.dataset import load_eval_set, load_splits, subset
from rdagent.evals.scoring import score_case
from rdagent.evals.trace import Tracer
from rdagent.systems import build_system, semantic

semantic.require_rerank_opt_in()  # experimental: the default reranker's license is unverified

DOMAINS = ("fda_manufacturing", "insurance")


def main(candidate: str) -> None:
    splits = load_splits()
    real_windows = semantic.windows
    recall: dict[str, dict[str, float]] = {}
    correct: dict[str, dict[str, bool]] = {}
    latency: dict[str, dict[str, float]] = {}
    for domain in DOMAINS:
        system = build_system("hybrid-rerank", domain)
        challenger = TextCrossEncoder(candidate, cache_dir=semantic.model_cache())
        cases = subset(load_eval_set(domain), "dev", splits).cases
        variants = (("current", system.reranker, real_windows), ("candidate", challenger, real_windows),
                    ("candidate-whole", challenger, lambda p: [p.text]))
        for name, reranker, windows in variants:
            system.reranker = reranker
            semantic.windows = windows
            times = []
            try:
                for case in cases:
                    start = time.perf_counter()
                    answer = system.answer(case.question, Tracer(case.id))
                    times.append(time.perf_counter() - start)
                    score = score_case(case, answer)
                    correct.setdefault(name, {})[case.id] = score.answer_correct
                    if case.answerable:
                        recall.setdefault(name, {})[case.id] = score.recall_at_5
            finally:
                semantic.windows = real_windows
            latency.setdefault(name, {})[domain] = statistics.median(times)
            print(f"{domain}: {name} done", flush=True)

    print(f"\ncurrent = {semantic.RERANK_MODEL}, candidate = {candidate} (dev split only)\n")
    for name, per_case in recall.items():
        parts = []
        for prefix in ("fda", "ins"):
            ids = sorted(i for i in per_case if i.startswith(prefix))
            whole = 100 * statistics.mean(per_case[i] for i in ids)
            half_a = 100 * statistics.mean(per_case[i] for i in ids[0::2])
            half_b = 100 * statistics.mean(per_case[i] for i in ids[1::2])
            acc = 100 * statistics.mean(v for k, v in correct[name].items() if k.startswith(prefix))
            parts.append(f"{prefix}: recall@5 {whole:.1f} (halves {half_a:.1f}/{half_b:.1f}) answer {acc:.1f}")
        p50 = ", ".join(f"{d} {s:.1f}s" for d, s in latency[name].items())
        print(f"{name:16s} " + "  ".join(parts) + f"  p50 {p50}")
    for name in ("candidate", "candidate-whole"):
        better = sorted(k for k, v in recall[name].items() if v > recall["current"][k] + 1e-9)
        worse = sorted(k for k, v in recall[name].items() if v < recall["current"][k] - 1e-9)
        print(f"{name} vs current: better {better}, worse {worse}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
