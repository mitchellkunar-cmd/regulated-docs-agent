"""The performance-only retrieval changes give exactly the old results, and the new switches work.

Old behavior is re-implemented here in its original, simple form (score every passage, sort the whole
corpus in Python) and compared against the optimized code on fixtures with deliberate ties.
"""

import math
from collections import Counter

import numpy as np
import pytest
from tests.test_structured import DOMAIN, PASSAGES, TITLES

from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord, text_hash
from rdagent.retrieval.embeddings import EmbedderSpec, EmbeddingStore, WindowConfig, context_line, windows
from rdagent.retrieval.index import build_index, load_or_build_index
from rdagent.retrieval.ranking import LazyList, ranking, tie_ranks
from rdagent.systems.structured import TOKENIZER, StructuredRetrieval, _plain, terms

# ---------- lazy ranking ----------


def python_order(scores, ids):
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), ids[i]))


@pytest.mark.parametrize("head", [2, 8, 128])
def test_lazy_ranking_equals_a_full_python_sort_with_ties(head):
    rng = np.random.default_rng(1)
    scores = rng.integers(0, 6, 600).astype(np.float64)  # many ties
    ids = [f"doc{rng.integers(0, 50)}#s{i}" for i in range(600)]
    r = ranking(scores, tie_ranks(ids), head=head)
    expected = python_order(scores, ids)
    assert r[:5] == expected[:5]  # read the head first, then the rest
    assert list(r) == expected
    assert len(r) == 600 and r[-1] == expected[-1]


def test_lazy_list_reads_only_what_it_needs():
    consumed = []

    def gen():
        for i in range(100):
            consumed.append(i)
            yield i

    lazy = LazyList(gen(), 100)
    assert lazy[:3] == [0, 1, 2] and len(consumed) == 3
    assert next(i for i in lazy if i == 10) == 10 and len(consumed) == 11
    assert lazy.tolist() == list(range(100))


# ---------- keyword index ----------


def naive_bm25(s: StructuredRetrieval, q: list[str]) -> list[float]:
    """The original per-passage scorer, from Counters."""
    docs = []
    for p in s.passages:
        heading, _, body = p.text.partition("\n")
        tf = Counter(terms(body))
        for t in terms(f"{p.title} {p.section}"):
            tf[t] += s.title_weight
        for t in terms(heading):
            tf[t] += s.heading_weight
        docs.append(tf)
    lengths = [sum(d.values()) for d in docs]
    avg = sum(lengths) / len(lengths)
    df = Counter(t for d in docs for t in d)
    n = len(docs)
    idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
    out = []
    for d, length in zip(docs, lengths, strict=True):
        score = 0.0
        for t in q:
            f = d.get(t, 0)
            if f:
                score += idf[t] * f * (s.k1 + 1) / (f + s.k1 * (1 - s.b + s.b * length / avg))
        out.append(score)
    return out


@pytest.mark.parametrize("question", ["failures investigated investigated", "suit within months",
                                      "Acme investigate", "nothing matches xyz"])
def test_inverted_index_scores_are_bit_identical_to_per_passage_scoring(question):
    s = StructuredRetrieval(PASSAGES, DOMAIN, TITLES)
    q = terms(question)
    assert s.bm25_scores(q).tolist() == naive_bm25(s, q)


def test_keyword_index_round_trips_through_its_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("RDA_INDEX_CACHE", str(tmp_path))
    passages = list(PASSAGES.values())
    built, lengths = load_or_build_index(passages, 3, 2, terms, TOKENIZER)
    assert len(list(tmp_path.glob("keyword-*.npz"))) == 1
    loaded, lengths2 = load_or_build_index(passages, 3, 2, terms, TOKENIZER)
    assert lengths.tolist() == lengths2.tolist() and set(built) == set(loaded)
    for t in built:
        assert built[t][0].tolist() == loaded[t][0].tolist() and built[t][1].tolist() == loaded[t][1].tolist()
    # Any change to what the index depends on gets a new cache entry.
    load_or_build_index(passages, 4, 2, terms, TOKENIZER)
    changed = passages[:-1] + [PassageRecord(**{**passages[-1].__dict__, "title": "Renamed"})]
    load_or_build_index(changed, 3, 2, terms, TOKENIZER)
    assert len(list(tmp_path.glob("keyword-*.npz"))) == 3


def test_index_counts_title_and_heading_weights():
    p = PassageRecord("d#1", "d", "x", "1", "Alpha", "Beta heading\nalpha body gamma", text_hash("x"))
    postings, lengths = build_index([p], 3, 2, terms)
    assert postings["alpha"][1].tolist() == [4.0]  # body 1 + title 3
    assert postings["beta"][1].tolist() == [2.0]  # heading 2
    # body alpha, body, gamma (3); title and section alpha, 1 at weight 3 (6); heading beta, heading at 2 (4)
    assert lengths.tolist() == [13]


@pytest.mark.parametrize("question", ["What did FDA find at Acme Widgets?", "How much notice to cancel a New York policy?",
                                      "zeta labs and acme", "nothing named here", ""])
def test_ngram_routing_matches_substring_routing(question):
    s = StructuredRetrieval(PASSAGES, DOMAIN, TITLES)
    text = _plain(question)
    expected = [ph for ph in s.aliases if ph in text]
    _, docs, phrases = s.route(question)
    assert phrases == [ph.strip() for ph in expected]
    assert docs == (set().union(*(s.aliases[ph] for ph in expected)) if expected else set())


def test_keyword_ranking_matches_a_full_python_sort():
    s = StructuredRetrieval(PASSAGES, DOMAIN, TITLES)
    for question in ["failed to investigate", "Acme Widgets investigate", "notice"]:
        _, routed, ranked, scores = s.keyword_ranking(question)
        top = max(scores) or 1.0
        key = [scores[i] + (s.route_bonus * top if s.passages[i].doc_id in routed else 0.0)
               for i in range(len(scores))]
        assert list(ranked) == python_order(key, [p.passage_id for p in s.passages])


# ---------- selection switches ----------


def ids(question, **kw):
    s = StructuredRetrieval(PASSAGES, DOMAIN, TITLES, **kw)
    return [p.passage_id for p, _ in s.retrieval(question, Tracer("t")).results]


def test_default_switches_change_nothing():
    q = "Did Acme Widgets and Zeta Labs fail to investigate?"
    assert ids(q) == ids(q, max_per_doc=3, allocate=1, neighbors=0, prefilter=False)


def test_allocation_places_each_named_documents_best_passages_in_turn():
    got = ids("Did Acme Widgets and Zeta Labs fail to investigate or respond?", allocate=2)
    # Acme has two passages, Zeta one: acme, zeta (round 1), then acme's second (round 2).
    assert got[:3] == ["wl-acme-1#Violation 1", "wl-zeta-2#Violation 1", "wl-acme-1#Conclusion"]


def test_prefilter_keeps_only_named_documents():
    got = ids("What did Acme Widgets fail to investigate?", prefilter=True)
    assert got and all(x.startswith("wl-acme-1#") for x in got)


def test_caps():
    s = StructuredRetrieval(PASSAGES, DOMAIN, TITLES, max_per_doc=None)
    assert s.cap(set(), [], 10) == 10
    s = StructuredRetrieval(PASSAGES, DOMAIN, TITLES, max_per_doc="dynamic")
    assert s.cap(set(), [], 10) == 10 and s.cap({"a", "b"}, [], 10) == 5 and s.cap({"a", "b", "c"}, [], 10) == 4
    s = StructuredRetrieval(PASSAGES, DOMAIN, TITLES, max_per_doc=2)
    assert s.cap(set(), [], 10) == 2 and s.cap({"a"}, [], 10) == 5  # one named document keeps k
    with pytest.raises(ValueError):
        StructuredRetrieval(PASSAGES, DOMAIN, TITLES, max_per_doc="lots")


def test_neighbors_follow_their_section_at_half_score():
    s = StructuredRetrieval(PASSAGES, DOMAIN, TITLES, neighbors=1)
    cited, routed, ranked, scores = s.keyword_ranking("Respond within 15 working days")
    out = s.select(ranked, scores, cited, routed, depth=2)
    assert out[0][0].passage_id == "wl-acme-1#Conclusion"
    assert out[1][0].passage_id == "wl-acme-1#Violation 1" and out[1][1] == pytest.approx(out[0][1] / 2)


# ---------- embeddings ----------


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def documents(self, texts, batch_size=64):
        self.calls.append(list(texts))
        return np.array([[len(t), 1.0, 0.0] for t in texts], dtype=np.float32) / 10


def test_embedding_store_embeds_only_new_text(tmp_path):
    spec = EmbedderSpec("fake", "fake/model", 3)
    store = EmbeddingStore(spec, root=tmp_path)
    fake = FakeEmbedder()
    first = store.get(["a", "bb", "a"], fake)
    assert fake.calls == [["a", "bb"]] and store.embedded_last == 2
    assert first[0].tolist() == first[2].tolist()
    reopened = EmbeddingStore(spec, root=tmp_path)  # persisted
    again = reopened.get(["bb", "ccc"], fake)
    assert fake.calls[-1] == ["ccc"] and reopened.embedded_last == 1
    assert again[0].tolist() == first[1].tolist()
    other = EmbeddingStore(EmbedderSpec("fake", "fake/model", 3, doc_prefix="passage: "), root=tmp_path)
    assert other.dir != store.dir  # a different preprocessing identity never shares vectors


def test_window_context_is_added_only_when_configured():
    p = PassageRecord("d#1", "d", "x", "1", "", "Heading\n" + " ".join(f"w{i}" for i in range(300)), "h")
    plain = windows(p)
    assert plain[0].startswith("Heading\n")
    cfg = WindowConfig(context="title")
    titled = windows(p, cfg, context_line(cfg, "Doc Title"))
    assert all(w.startswith("Doc Title\nHeading\n") for w in titled) and len(titled) == len(plain)
    small = windows(p, WindowConfig(window=80, stride=40))
    assert len(small) > len(plain)
    meta = context_line(WindowConfig(context="title+meta"), "T", {"doc_type": "statute", "jurisdiction": "NY"})
    assert meta == "T | statute | NY"


def test_window_aggregation_matches_the_original():
    semantic = pytest.importorskip("rdagent.systems.semantic")
    rng = np.random.default_rng(3)
    owner = np.sort(rng.integers(0, 40, 200))
    owner = np.concatenate([np.arange(40), owner])  # every passage has a window
    owner.sort()
    sims = rng.standard_normal(len(owner)).astype(np.float32)
    idx = semantic.EmbeddingIndex.__new__(semantic.EmbeddingIndex)
    idx.owner, idx.n_passages, idx.aggregate = owner, 40, "max"
    idx.starts = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    idx.window_sims = lambda q: sims
    best = np.full(40, -1.0, dtype=np.float32)
    np.maximum.at(best, owner, sims)
    assert idx.passage_scores("q").tolist() == best.tolist()
    idx.aggregate = "top2"
    top2 = idx.passage_scores("q")
    for i in range(40):
        vals = sorted(sims[owner == i], reverse=True)
        expect = (vals[0] + (vals[1] if len(vals) > 1 else vals[0])) / 2
        assert top2[i] == pytest.approx(expect)


def test_rrf_matches_the_loop():
    semantic = pytest.importorskip("rdagent.systems.semantic")
    rankings = [[3, 1, 0, 2], [0, 2]]
    fused = semantic.rrf(rankings, 5, 60, 3)
    expected = np.zeros(5)
    for r in rankings:
        for rank, i in enumerate(r[:3], start=1):
            expected[i] += 1.0 / (60 + rank)
    assert fused.tolist() == expected.tolist()


# ---------- vector prefilter modes ----------


class FixedIndex:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float32)

    def passage_scores(self, question):
        return self.scores


def hybrid(prefilter, scores):
    semantic = pytest.importorskip("rdagent.systems.semantic")
    h = semantic.HybridRetrieval.__new__(semantic.HybridRetrieval)
    h.s = StructuredRetrieval(PASSAGES, DOMAIN, TITLES, prefilter=prefilter == "both")
    h.index, h.dups, h.preferred, h.dedupe_mode, h.prefilter = FixedIndex(scores), None, [], "off", prefilter
    return h


@pytest.mark.parametrize("mode", ["none", "vector", "boost", "both"])
def test_vector_prefilter_modes(mode, monkeypatch):
    semantic = pytest.importorskip("rdagent.systems.semantic")
    seen = {}
    real_rrf = semantic.rrf

    def spy(rankings, n, k, depth):
        seen["kw"], seen["vec"] = list(rankings[0][:depth]), list(rankings[1][:depth])
        return real_rrf(rankings, n, k, depth)

    monkeypatch.setattr(semantic, "rrf", spy)
    # Vector scores favor Zeta's letter; the question names Acme.
    scores = [0.1, 0.1, 0.3, 0.2, 0.9, 0.0, 0.0]
    hybrid(mode, scores).fused("What did Acme Widgets fail to investigate?")
    acme = {2, 3}
    if mode == "none":
        assert seen["vec"][0] == 4
    elif mode == "vector":
        assert set(seen["vec"]) == acme
    elif mode == "boost":
        assert set(seen["vec"][:2]) == acme and seen["vec"][2] == 4 and len(seen["vec"]) == 7
    else:
        assert set(seen["vec"]) == acme and set(seen["kw"]) == acme


def _rec(pid: str, text: str) -> PassageRecord:
    doc, sec = pid.split("#")
    return PassageRecord(pid, doc, "x", sec, "T", text, text_hash(text))


def test_glossary_layouts_and_scope():
    from rdagent.retrieval.glossary import Glossary, parse_definitions

    cfr = ("§ 210.3 Definitions.\n(b) The following definitions of terms apply to this part and to parts 211,"
           " 225, and 226 of this chapter.\n(1)\nBatch\nmeans a specific quantity of a drug.\n(2)\nStrength\n"
           "means:\n(i) The concentration of the drug substance.")
    sfip = "II Definitions\n1.\nAct.\nThe National Flood Insurance Act of 1968.\n2.\nBasement.\nAny area below ground."
    inline = "Section 2 Definitions\n1. **Covered Property** means the buildings at the premises."
    assert parse_definitions(cfr) == {"Batch": "a specific quantity of a drug.",
                                      "Strength": "(i) The concentration of the drug substance."}
    assert parse_definitions(sfip) == {"Basement": "Any area below ground."}  # "Act" is under 4 characters
    assert parse_definitions(inline) == {"Covered Property": "the buildings at the premises."}
    g = Glossary([_rec("21-cfr-210#210.3", cfr), _rec("p#2", inline)])
    assert sorted(g.terms) == ["21-cfr-210", "21-cfr-211", "21-cfr-225", "21-cfr-226", "p"]
    user = _rec("21-cfr-211#211.10", "§ 211.10 Records.\nEach batch record shows strength.")
    assert g.line(user, user.text) == ("Definitions: Batch: a specific quantity of a drug. "
                                       "Strength: (i) The concentration of the drug substance.")
    assert g.line(_rec("21-cfr-210#210.3", cfr), cfr) == ""  # the definitions section itself
    assert g.line(_rec("other#1", "x\nbatch"), "x\nbatch") == ""  # out of scope


def test_defs_context_appends_to_each_window():
    from rdagent.retrieval.glossary import Glossary

    g = Glossary([_rec("p#2", "Section 2 Definitions\n1. **Stock** means raw materials.")])
    p = _rec("p#5", "Section 5 Loss\n" + " ".join(["word"] * 10 + ["stock"] + ["word"] * 10))
    out = windows(p, WindowConfig(window=8, stride=8, context="title+defs"), "Policy", g)
    assert all(w.startswith("Policy\nSection 5 Loss\n") for w in out)
    assert [w.endswith("Definitions: Stock: raw materials.") for w in out] == [False, True, False]
    assert windows(p, WindowConfig(window=8, stride=8), "", g) == windows(p, WindowConfig(window=8, stride=8))
