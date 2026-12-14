"""Vectorless structured retrieval: the corpus's own structure, then keywords.

Regulations, policies and enforcement letters are written to be navigated by citation and by
name, so this system does what a person would do before it searches by keyword:

1. Section lookup. A question that cites a section ("211.137(a)", "61.6") gets that section.
2. Document routing. A question that names a document gets steered to it. Names come from the
   document titles (company names on warning letters) and from the aliases in the domain file
   ("the New York policy", "the flood policy").
3. Fielded keyword search. BM25 over stemmed text, with a passage's title and heading weighted
   above its body, and a bonus for passages in routed documents.
4. Diversity. No document fills more than `max_per_doc` of the top results unless the question
   is routed to that document alone, so multi-document questions keep their second source.

The answer is extractive, as in the baseline: the top passages' text, cited. No model is called,
so results are deterministic and free.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from rdagent.domain import Domain
from rdagent.evals.schema import Citation
from rdagent.evals.system import Answer
from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord
from rdagent.retrieval import Retrieval
from rdagent.retrieval.index import load_or_build_index
from rdagent.retrieval.ranking import LazyList, ranking, tie_ranks
from rdagent.systems.bm25 import STOPWORDS

RETRIEVED_DEPTH = 10  # ranked results every system reports, for recall@10 and MRR; answers use the top k
_WORD = re.compile(r"\d+\.\d+[a-z]?|[a-z0-9]+")
_CITE = re.compile(r"\b(\d{2,3})\.(\d{1,3})(?:\([a-z0-9]+\))*")
_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "edly", "ies", "ied", "ed", "es", "s", "ly")
_CORPORATE = frozenset(
    "inc llc ltd co corp corporation limited company kgaa ag gmbh usa dba d b a the partnership general".split()  # noqa: SIM905
)


# Bump STEMMER_VERSION whenever stem() or terms() changes behavior: it is part of the keyword index's
# cache key, along with the token pattern, suffixes and stopwords.
STEMMER_VERSION = 1
TOKENIZER = "stem-v{}-{}".format(STEMMER_VERSION, hashlib.sha256(
    json.dumps([_WORD.pattern, list(_SUFFIXES), sorted(STOPWORDS)]).encode("utf-8")).hexdigest()[:12])


def stem(word: str) -> str:
    """A light suffix stripper: enough to match shipped/shipping and investigate/investigation."""
    if len(word) <= 4 or word[0].isdigit():
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            word = word[: -len(suf)]
            break
    word = word[:-1] if word.endswith("e") and len(word) > 5 else word
    # Collapse a doubled final consonant: cancell -> cancel, shipp -> ship.
    if len(word) > 4 and word[-1] == word[-2] and word[-1] not in "aeious":
        word = word[:-1]
    return word


def terms(text: str) -> list[str]:
    return [stem(t) for t in _WORD.findall(text.lower()) if t not in STOPWORDS]


def _plain(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower().replace("’", "'")).strip() + " "


class StructuredRetrieval:
    name = "structured"

    def __init__(self, passages: dict[str, PassageRecord], domain: Domain, doc_titles: dict[str, str], *,
                 k: int = 5, cite: int = 2, k1: float = 1.2, b: float = 0.75, title_weight: int = 3,
                 heading_weight: int = 2, route_bonus: float = 0.6, max_per_doc: int | str | None = 3,
                 min_overlap: float = 0.5, allocate: int = 1, neighbors: int = 0,
                 prefilter: bool = False) -> None:
        # Experiment switches (the defaults are the released behavior):
        #   max_per_doc  an int cap, None for no cap, or "dynamic" (no cap when no document is named;
        #                an even share of the list per named document when two or more are named)
        #   allocate     how many of each named document's best passages are placed up front
        #   neighbors    for the top n results, add the sections just before and after them
        #   prefilter    rank only the named documents' passages when the question names any
        if not (max_per_doc is None or max_per_doc == "dynamic" or isinstance(max_per_doc, int)):
            raise ValueError(f"max_per_doc must be an int, None or 'dynamic', not {max_per_doc!r}")
        self.allocate, self.neighbors, self.prefilter = allocate, neighbors, prefilter
        self.passages = list(passages.values())
        self.by_id = passages
        self.index = {p.passage_id: i for i, p in enumerate(self.passages)}
        self.k, self.cite, self.k1, self.b = k, cite, k1, b
        self.title_weight, self.heading_weight = title_weight, heading_weight
        self.route_bonus, self.max_per_doc, self.min_overlap = route_bonus, max_per_doc, min_overlap

        # Fielded term counts as an inverted index: term -> (passage indices, counts). Scoring a question
        # touches only the passages that contain its terms, instead of every passage.
        self.postings, self.lengths = load_or_build_index(self.passages, title_weight, heading_weight,
                                                          terms, TOKENIZER)
        self.avg_len = float(self.lengths.sum()) / len(self.lengths)
        n = len(self.passages)
        self.idf = {t: math.log(1 + (n - len(ix) + 0.5) / (len(ix) + 0.5)) for t, (ix, _) in self.postings.items()}
        # The length part of BM25's denominator, per passage, computed in the same order as before.
        self._norm = self.k1 * ((1 - self.b) + ((self.b * self.lengths) / self.avg_len))
        self.tie = tie_ranks([p.passage_id for p in self.passages])
        self.doc_rows: dict[str, np.ndarray] = {}
        for i, p in enumerate(self.passages):
            self.doc_rows.setdefault(p.doc_id, []).append(i)  # type: ignore[arg-type]
        self.doc_rows = {d: np.array(ix) for d, ix in self.doc_rows.items()}

        self.sections = {p.section: p.passage_id for p in self.passages if _CITE.fullmatch(p.section or "")}
        self.aliases = self._build_aliases(domain, doc_titles)
        # Alias phrases as token tuples, so routing looks up the question's n-grams instead of testing
        # every alias against the question. Same matches: an alias is " w1 w2 " and the question
        # " ... w1 w2 ... ", so substring containment is contiguous-token containment.
        self._alias_keys = {tuple(ph.split()): ph for ph in self.aliases if ph.strip()}
        self._alias_order = {ph: i for i, ph in enumerate(self.aliases)}
        self._alias_max = max((len(k) for k in self._alias_keys), default=0)
        # Stemmed key phrase -> stemmed terms it adds. Matching on stems means "emptied" finds "empty".
        self.synonym_map = dict(domain.query_synonyms)
        self.synonyms: list[tuple[tuple[str, ...], list[str]]] = []
        for phrase, targets in domain.query_synonyms.items():
            key = tuple(terms(phrase))
            if not key:
                raise ValueError(f"query synonym {phrase!r} is only stopwords")
            self.synonyms.append((key, [t for target in targets for t in terms(target)]))

    # -- routing ---------------------------------------------------------------------------------

    def _build_aliases(self, domain: Domain, doc_titles: dict[str, str]) -> dict[str, set[str]]:
        """alias phrase -> document ids. Company names come from letter titles; a lone first word
        counts as an alias only when it is rare outside that company's own letter."""
        aliases: dict[str, set[str]] = defaultdict(set)
        for doc_id, phrases in domain.document_aliases.items():
            for phrase in phrases:
                aliases[_plain(phrase)].add(doc_id)
        names: list[tuple[str, list[str]]] = []
        for doc_id, title in doc_titles.items():
            if not doc_id.startswith("wl-"):
                continue
            for name in re.split(r"\bd/b/a\b|\bd\.b\.a\.?|\s-\s", title, flags=re.IGNORECASE):
                words = [w for w in _plain(name).split() if w not in _CORPORATE]
                if words:
                    names.append((doc_id, words))
        # How many passages of each document contain each candidate first word (only those words).
        firsts = {words[0] for _, words in names}
        outside: dict[str, Counter] = defaultdict(Counter)
        for p in self.passages:
            for w in firsts.intersection(_plain(p.text).split()):
                outside[w][p.doc_id] += 1
        for doc_id, words in names:
            aliases[" " + " ".join(words) + " "].add(doc_id)
            first = words[0]
            elsewhere = sum(c for d, c in outside[first].items() if d != doc_id)
            if len(first) >= 3 and elsewhere < 3:
                aliases[f" {first} "].add(doc_id)
        return aliases

    def route(self, question: str) -> tuple[list[str], set[str], list[str]]:
        """(passage ids the question cites directly, document ids it names, the naming phrases)."""
        cited = []
        for m in _CITE.finditer(question):
            pid = self.sections.get(f"{m.group(1)}.{m.group(2)}")
            if pid and pid not in cited:
                cited.append(pid)
        toks = _plain(question).split()
        found = {self._alias_keys[key] for i in range(len(toks))
                 for n in range(1, min(self._alias_max, len(toks) - i) + 1)
                 if (key := tuple(toks[i:i + n])) in self._alias_keys}
        phrases = sorted(found, key=self._alias_order.__getitem__)
        docs: set[str] = set().union(*(self.aliases[ph] for ph in phrases)) if phrases else set()
        return cited, docs, [ph.strip() for ph in phrases]

    # -- scoring ---------------------------------------------------------------------------------

    def bm25_scores(self, q: list[str]) -> np.ndarray:
        """BM25 for every passage, from the postings of the question's terms only. Each term adds
        idf * f * (k1 + 1) / (f + norm) in the question's term order, the same floating-point
        operations in the same order as scoring passage by passage, so scores are bit-identical."""
        s = np.zeros(len(self.passages))
        for t in q:
            post = self.postings.get(t)
            if post is None:
                continue
            ix, f = post
            s[ix] += self.idf[t] * f * (self.k1 + 1) / (f + self._norm[ix])
        return s

    def passage_terms(self, i: int) -> set[str]:
        """The stemmed terms indexed for one passage (title, section, heading and body)."""
        p = self.passages[i]
        heading, _, body = p.text.partition("\n")
        return set(terms(body)) | set(terms(f"{p.title} {p.section}")) | set(terms(heading))

    def config(self) -> dict[str, Any]:
        return {"k": self.k, "cite": self.cite, "k1": self.k1, "b": self.b, "title_weight": self.title_weight,
                "heading_weight": self.heading_weight, "route_bonus": self.route_bonus,
                "max_per_doc": self.max_per_doc, "min_overlap": self.min_overlap, "model": "none",
                "allocate": self.allocate, "neighbors": self.neighbors, "prefilter": self.prefilter,
                "passages": len(self.passages), "aliases": len(self.aliases),
                "query_synonyms": self.synonym_map}

    def query_terms(self, question: str) -> list[str]:
        """The stemmed terms BM25 scores. Words that only name a document match every passage in it,
        so they don't rank within it and are left out."""
        _, _, phrases = self.route(question)
        named = {t for ph in phrases for t in terms(ph)}
        base = terms(question)
        q = [t for t in base if t not in named] or base
        return q + [t for t in self.expansions(base) if t not in q]

    def expansions(self, question_terms: list[str]) -> list[str]:
        """Document vocabulary for the plain phrases in the question, from the domain's query_synonyms."""
        out: list[str] = []
        for key, added in self.synonyms:
            n = len(key)
            if any(tuple(question_terms[i:i + n]) == key for i in range(len(question_terms) - n + 1)):
                out += [t for t in added if t not in out]
        return out

    def keyword_ranking(self, question: str) -> tuple[list[str], set[str], LazyList, np.ndarray]:
        """Section lookup, routing and fielded BM25, before diversity: (cited passage ids, routed
        document ids, all passage indices best first, BM25 scores). Other systems reuse this."""
        cited, routed, _ = self.route(question)
        q = self.query_terms(question)
        scores = self.bm25_scores(q)
        top = float(scores.max()) if len(scores) else 0.0
        top = top or 1.0
        key = scores.copy()
        bonus = self.route_bonus * top
        for doc in routed:
            rows = self.doc_rows.get(doc)
            if rows is not None:
                key[rows] = scores[rows] + bonus
        if self.prefilter and routed:
            rows = np.concatenate([self.doc_rows[d] for d in sorted(routed) if d in self.doc_rows])
            sub = ranking(key[rows], self.tie[rows])
            ranked = LazyList((int(rows[i]) for i in sub), len(rows))
        else:
            ranked = ranking(key, self.tie)
        return cited, routed, ranked, scores

    def cap(self, routed: set[str], cited: list[str], depth: int) -> int:
        if self.max_per_doc == "dynamic":
            return depth if len(routed) < 2 else math.ceil(depth / len(routed))
        if self.max_per_doc is None:
            return depth
        return self.k if len(routed) == 1 and not cited else self.max_per_doc

    def select(self, ranked: Sequence[int], scores: Sequence[float], cited: list[str],
               routed: set[str], depth: int | None = None) -> list[tuple[PassageRecord, float]]:
        """Pick the top results: cited sections first, then each routed document's best passages
        (`allocate` of them, taken in turn), then the rest in order, with no document taking more than
        its cap. Returns `depth` results (default k); the selection is greedy, so the first k never
        depend on depth."""
        k = depth or self.k
        out: list[tuple[PassageRecord, float]] = [(self.by_id[pid], float("inf")) for pid in cited]
        have = {p.passage_id for p, _ in out}
        per_doc: Counter = Counter(p.doc_id for p, _ in out)
        cap = self.cap(routed, cited, k)
        if routed:
            need = {d: min(self.allocate, len(self.doc_rows.get(d, ()))) for d in routed}
            best: dict[str, list[int]] = {d: [] for d in routed}
            if any(need.values()):
                for i in ranked:
                    doc = self.passages[i].doc_id
                    if doc in best and len(best[doc]) < need[doc]:
                        best[doc].append(i)
                        if all(len(best[d]) >= need[d] for d in routed):
                            break
            for r in range(self.allocate):
                for doc in sorted(routed):
                    if r < len(best[doc]) and self.passages[best[doc][r]].passage_id not in have:
                        i = best[doc][r]
                        out.append((self.passages[i], float(scores[i])))
                        have.add(self.passages[i].passage_id)
                        per_doc[doc] += 1
        for i in ranked:
            if len(out) >= k:
                break
            p = self.passages[i]
            if p.passage_id in have or per_doc[p.doc_id] >= cap:
                continue
            out.append((p, float(scores[i])))
            have.add(p.passage_id)
            per_doc[p.doc_id] += 1
        if self.neighbors:
            out = self._with_neighbors(out, k)
        return out[:k]

    def _with_neighbors(self, out: list[tuple[PassageRecord, float]], k: int) -> list[tuple[PassageRecord, float]]:
        """Insert the sections just before and after each of the top `neighbors` results, right behind
        it, scored at half its score (so they rank below it and the evidence answerer doesn't cite them
        by default). Neighbors are adjacent passages of the same document, in document order."""
        finite = [s for _, s in out if s not in (float("inf"), float("-inf"))]
        fallback = max(finite) if finite else 0.0
        have = {p.passage_id for p, _ in out}
        result: list[tuple[PassageRecord, float]] = []
        for pos, (p, s) in enumerate(out):
            result.append((p, s))
            if pos >= self.neighbors:
                continue
            i = self.index[p.passage_id]
            for j in (i - 1, i + 1):
                if 0 <= j < len(self.passages):
                    q = self.passages[j]
                    if q.doc_id == p.doc_id and q.passage_id not in have:
                        base = s if s not in (float("inf"), float("-inf")) else fallback
                        result.append((q, 0.5 * base))
                        have.add(q.passage_id)
        return result[:k]

    def retrieval(self, question: str, tracer: Tracer) -> Retrieval:
        q = self.query_terms(question)
        with tracer.span("retrieve", strategy="structured", query_terms=q) as span:
            cited, routed, ranked, scores = self.keyword_ranking(question)
            out = self.select(ranked, scores, cited, routed, RETRIEVED_DEPTH)
            span.set(cited_sections=cited, routed_documents=sorted(routed), results=_results(out))
        return Retrieval(out, cited, routed, q)

    def retrieve(self, question: str, tracer: Tracer) -> list[tuple[PassageRecord, float]]:
        return self.retrieval(question, tracer).results

    def extractive_answer(self, question: str, results: list[tuple[PassageRecord, float]],
                          tracer: Tracer) -> Answer:
        """Quote the top passages, or abstain when the best one shares too few of the question's words."""
        with tracer.span("generate", strategy="extractive", model="none") as span:
            q = set(terms(question))
            top_terms = self.passage_terms(self.index[results[0][0].passage_id]) if results else set()
            overlap = len(q & top_terms) / len(q) if q else 0.0
            cited_directly = bool(results) and results[0][1] == float("inf")
            abstained = not cited_directly and overlap < self.min_overlap
            span.set(top_overlap=round(overlap, 4), abstained=abstained)
            tracer.record_usage(span, "none", 0, 0)
        retrieved = [Citation(doc_id=p.doc_id, section=p.section) for p, _ in results]
        if abstained:
            return Answer("The documents in this collection don't answer that.", [], True, retrieved)
        top = [p for p, _ in results[: self.cite]]
        return Answer("\n\n".join(p.text for p in top), retrieved[: self.cite], False, retrieved)

    def answer(self, question: str, tracer: Tracer) -> Answer:
        return self.extractive_answer(question, self.retrieve(question, tracer), tracer)


def _results(out: list[tuple[PassageRecord, float]]) -> list[dict[str, Any]]:
    """Trace-friendly results. Cited sections show "cited"; a passage that was never scored (a routed
    document's best passage from outside a rerank pool) shows null, since -inf isn't valid JSON."""
    def show(s: float) -> str | float | None:
        if s == float("inf"):
            return "cited"
        return None if s == float("-inf") else round(s, 4)

    return [{"passage_id": p.passage_id, "score": show(s)} for p, s in out]
