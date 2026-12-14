"""A deterministic, model-free baseline: BM25 keyword retrieval with an extractive answer.

It exists for two reasons. It is the floor every real system has to beat, and because it needs
no API key and gives the same answer every time, CI can run the whole harness on every push and
the regression gate means something.

The "answer" is the text of the top passages, cited. The system abstains when the best passage
shares too few of the question's content words, a crude stand-in for "the documents don't say".
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from rdagent.evals.schema import Citation
from rdagent.evals.system import Answer
from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord

_TOKEN = re.compile(r"\d+\.\d+[a-z]?|[a-z0-9]+(?:'[a-z]+)?")
STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how if in is it its may must of on or our
    that the their them then there these they this to under was we what when where which who will with
    would you your shall not no any all than into such about after before did""".split()  # noqa: SIM905 - reads better as one string
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Baseline:
    name = "bm25-baseline"

    def __init__(self, passages: dict[str, PassageRecord], *, k: int = 5, cite: int = 2,
                 k1: float = 1.5, b: float = 0.75, min_overlap: float = 0.5) -> None:
        self.passages = list(passages.values())
        self.k, self.cite, self.k1, self.b, self.min_overlap = k, cite, k1, b, min_overlap
        self.docs = [Counter(tokenize(f"{p.title} {p.text}")) for p in self.passages]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def config(self) -> dict[str, Any]:
        return {"k": self.k, "cite": self.cite, "k1": self.k1, "b": self.b, "min_overlap": self.min_overlap,
                "model": "none", "passages": len(self.passages)}

    def _score(self, terms: list[str], i: int) -> float:
        d, length = self.docs[i], self.lengths[i]
        score = 0.0
        for t in terms:
            f = d.get(t, 0)
            if f:
                score += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
        return score

    def answer(self, question: str, tracer: Tracer) -> Answer:
        terms = tokenize(question)
        with tracer.span("retrieve", strategy="bm25", query_terms=terms) as span:
            ranked = sorted(range(len(self.docs)), key=lambda i: (-self._score(terms, i), self.passages[i].passage_id))
            top = [self.passages[i] for i in ranked[: self.k]]
            span.set(results=[{"passage_id": p.passage_id, "score": round(self._score(terms, i), 4)}
                              for p, i in zip(top, ranked[: self.k], strict=True)])
        with tracer.span("generate", strategy="extractive", model="none") as span:
            unique = set(terms)
            overlap = len(unique & set(self.docs[ranked[0]])) / len(unique) if unique else 0.0
            abstained = overlap < self.min_overlap
            span.set(top_overlap=round(overlap, 4), abstained=abstained)
            tracer.record_usage(span, "none", 0, 0)
        # The answer uses the top k; ten are reported so recall@10 and MRR can be measured.
        retrieved = [Citation(doc_id=self.passages[i].doc_id, section=self.passages[i].section) for i in ranked[:10]]
        if abstained:
            return Answer("The documents in this collection don't answer that.", [], True, retrieved)
        cited = top[: self.cite]
        return Answer("\n\n".join(p.text for p in cited), retrieved[: self.cite], False, retrieved)
