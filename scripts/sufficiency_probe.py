"""Dev-only probe: does a cross-encoder relevance score separate questions the corpus answers from
questions it doesn't? (E10 in docs/EXPERIMENTS.md.)

    python scripts/sufficiency_probe.py results/bench/sufficiency_probe_dev.json

For each dev question: structured retrieval's top 5 sections, every window scored against the question
by the ms-marco MiniLM cross-encoder (already used by hybrid-rerank; no new download), and the best
score. Prints, per domain and threshold, how many questions to decline fall below it and how many
answerable questions would be wrongly declined. Reads no test questions.
"""

import json
import sys
from pathlib import Path

import numpy as np
from fastembed.rerank.cross_encoder import TextCrossEncoder

from rdagent.evals.dataset import load_eval_set, load_splits, subset
from rdagent.evals.trace import Tracer
from rdagent.retrieval.embeddings import model_cache
from rdagent.systems import _structured
from rdagent.systems.semantic import RERANK_MODEL, require_rerank_opt_in, windows

require_rerank_opt_in()  # experimental: this reranker's license is unverified

ce = TextCrossEncoder(RERANK_MODEL, cache_dir=model_cache())
splits = load_splits()
rows = []
for dom in ("fda_manufacturing", "insurance"):
    s, _ = _structured(dom)
    for c in subset(load_eval_set(dom), "dev", splits).cases:
        r = s.retrieval(c.question, Tracer(c.id))
        top = r.passages[:5]
        texts = [w for p in top for w in windows(p)]
        sc = [float(x) for x in ce.rerank(c.question, texts, batch_size=32)]
        rows.append({"id": c.id, "dom": dom, "answerable": c.answerable, "ce_max": max(sc),
                     "ce_top1": max(float(x) for x in ce.rerank(c.question, windows(top[0])))})
Path(sys.argv[1]).write_text(json.dumps(rows, indent=1), encoding="utf-8")
for dom in ("fda_manufacturing", "insurance"):
    for key in ("ce_max", "ce_top1"):
        a = sorted(r[key] for r in rows if r["dom"] == dom and r["answerable"])
        u = sorted(r[key] for r in rows if r["dom"] == dom and not r["answerable"])
        below = sum(x < max(u) for x in a)
        print(dom, key, "unanswerable", [round(x, 2) for x in u], "answerable min/median",
              round(a[0], 2), round(float(np.median(a)), 2), f"answerable below max-unanswerable: {below}/{len(a)}")
for dom in ("fda_manufacturing", "insurance"):
    rs = [r for r in rows if r["dom"] == dom]
    for t in (-6, -4, -3, -2, -1, 0):
        caught = sum(1 for r in rs if not r["answerable"] and r["ce_max"] < t)
        lost = sum(1 for r in rs if r["answerable"] and r["ce_max"] < t)
        print(f"{dom} threshold {t}: declines {caught} of {sum(not r['answerable'] for r in rs)} to decline, "
              f"wrongly declines {lost} of {sum(r['answerable'] for r in rs)} answerable")
