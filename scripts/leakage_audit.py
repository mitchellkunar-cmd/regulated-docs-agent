"""Leakage audit: how independent is the test split from dev, and the adversarial set from both?

    python scripts/leakage_audit.py [--json results/bench/leakage.json]

Measures, per domain, with no model calls (bge-small runs locally):

- Question level: for each test question, its most similar dev question, by content-word Jaccard and
  by bge-small cosine. Pairs above the thresholds are listed for a person to read.
- Passage level: test cases whose gold passages are also gold for a dev case.
- Document level: test cases whose gold documents all appear among dev gold documents.
- Near-duplicate passages: test gold passages that are not dev gold but whose text is nearly identical
  (5-gram Jaccard >= 0.8, the same rule the hybrid retriever uses) to a dev gold passage, such as the
  same clause in another flood policy form.
- Required facts that appear verbatim in both splits.
- Exposure: how many recorded runs have scored the test split (audit ledger).

None of this proves or disproves overfitting. It says how far a dev-tuned change could have learned
something the test questions also need, and so how much weight test can bear.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from rdagent.evals.dataset import EVALS, load_eval_set, load_splits, normalize, subset
from rdagent.ingest import load_passages
from rdagent.systems.structured import terms

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("fda_manufacturing", "insurance")
JACCARD_FLAG = 0.5
COSINE_FLAG = 0.85
NEAR_DUP = 0.8


def content(text: str) -> set[str]:
    return set(terms(text))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def embed(texts: list[str]) -> np.ndarray:
    from rdagent.retrieval.embeddings import DEFAULT_EMBEDDER, EMBEDDERS, Embedder

    return Embedder(EMBEDDERS[DEFAULT_EMBEDDER]).documents(texts)


def test_exposure() -> int:
    ledger = ROOT / "evals" / "audit" / "ledger.jsonl"
    n = 0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if line.strip() and '"split": "test"' in line:
            n += 1
    return n


def audit(domain: str) -> dict:
    es = load_eval_set(domain)
    splits = load_splits()
    dev, test = subset(es, "dev", splits).cases, subset(es, "test", splits).cases
    adv = load_eval_set(domain, root=EVALS / "adversarial").cases
    passages = load_passages(domain)

    qs = [c.question for c in dev + test + adv]
    vec = embed(qs)
    dv, tv, av = vec[:len(dev)], vec[len(dev):len(dev) + len(test)], vec[len(dev) + len(test):]
    dwords = [content(c.question) for c in dev]

    def nearest(cases, vectors):
        rows = []
        for c, v in zip(cases, vectors, strict=True):
            cos = dv @ v
            j = [jaccard(content(c.question), w) for w in dwords]
            ic, ij = int(np.argmax(cos)), int(np.argmax(j))
            rows.append({"case": c.id, "nearest_dev_by_cosine": dev[ic].id, "cosine": round(float(cos[ic]), 3),
                         "nearest_dev_by_jaccard": dev[ij].id, "jaccard": round(j[ij], 3)})
        return rows

    test_q, adv_q = nearest(test, tv), nearest(adv, av)

    dev_gold = {c.passage_id for case in dev for c in case.gold_citations}
    dev_docs = {c.doc_id for case in dev for c in case.gold_citations}
    dev_shingles = {pid: shingles(passages[pid].text) for pid in dev_gold if pid in passages}
    answerable_test = [c for c in test if c.answerable]

    shared_passage, shared_docs_only, near_dup = [], [], []
    for case in answerable_test:
        gold = {c.passage_id for c in case.gold_citations}
        if gold & dev_gold:
            shared_passage.append({"case": case.id, "shared": sorted(gold & dev_gold)})
        elif {c.doc_id for c in case.gold_citations} <= dev_docs:
            shared_docs_only.append(case.id)
        for pid in sorted(gold - dev_gold):
            if pid not in passages:
                continue
            s = shingles(passages[pid].text)
            best = max(((jaccard(s, ds), d) for d, ds in dev_shingles.items()), default=(0.0, ""))
            if best[0] >= NEAR_DUP:
                near_dup.append({"case": case.id, "passage": pid, "dev_passage": best[1], "jaccard": round(best[0], 3)})

    dev_facts = {normalize(f) for c in dev for f in c.required_facts}
    shared_facts = sorted({(c.id, f) for c in test for f in c.required_facts if normalize(f) in dev_facts})

    return {
        "domain": domain,
        "dev": len(dev), "test": len(test), "adversarial": len(adv), "test_answerable": len(answerable_test),
        "test_questions_flagged": [r for r in test_q if r["cosine"] >= COSINE_FLAG or r["jaccard"] >= JACCARD_FLAG],
        "adversarial_questions_flagged": [r for r in adv_q if r["cosine"] >= COSINE_FLAG or r["jaccard"] >= JACCARD_FLAG],
        "test_cosine_p50": round(float(np.median([r["cosine"] for r in test_q])), 3),
        "test_cosine_max": max(r["cosine"] for r in test_q),
        "test_cases_sharing_a_gold_passage_with_dev": shared_passage,
        "test_cases_with_all_gold_documents_in_dev_but_no_shared_passage": shared_docs_only,
        "test_gold_passages_near_duplicate_of_dev_gold": near_dup,
        "required_facts_in_both_splits": [{"case": c, "fact": f} for c, f in shared_facts],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    out = {"test_runs_in_ledger": test_exposure(), "thresholds": {"jaccard": JACCARD_FLAG, "cosine": COSINE_FLAG,
           "near_duplicate_5gram": NEAR_DUP}, "domains": [audit(d) for d in DOMAINS]}
    print(f"test-split runs recorded in the audit ledger: {out['test_runs_in_ledger']}")
    for d in out["domains"]:
        print(f"\n== {d['domain']}: dev {d['dev']}, test {d['test']} ({d['test_answerable']} answerable), adversarial {d['adversarial']}")
        print(f"  test-to-nearest-dev cosine: median {d['test_cosine_p50']}, max {d['test_cosine_max']}")
        for k in ("test_questions_flagged", "adversarial_questions_flagged"):
            print(f"  {k}: {len(d[k])}")
            for r in d[k]:
                print(f"    {r}")
        print(f"  test cases sharing a gold passage with dev: {len(d['test_cases_sharing_a_gold_passage_with_dev'])}")
        print(f"  test cases whose gold documents are all dev gold documents (no shared passage): "
              f"{len(d['test_cases_with_all_gold_documents_in_dev_but_no_shared_passage'])}")
        print(f"  test gold passages near-duplicating a dev gold passage: {len(d['test_gold_passages_near_duplicate_of_dev_gold'])}")
        print(f"  required facts in both splits: {len(d['required_facts_in_both_splits'])}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
