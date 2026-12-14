"""Model-free parts of the semantic systems: windowing, fusion and near-duplicate suppression.

The embedding and reranking models themselves are exercised by the eval runs in CI, not here.
"""

import pytest

np = pytest.importorskip("numpy")
semantic = pytest.importorskip("rdagent.systems.semantic")

from rdagent.ingest import PassageRecord, text_hash


def p(pid: str, body: str) -> PassageRecord:
    doc, _, section = pid.partition("#")
    text = f"{pid}\n{body}"
    return PassageRecord(pid, doc, "x", section, "", text, text_hash(text))


def words(prefix: str, n: int = 60) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


# ---------- windows ----------

def test_short_passages_are_one_window():
    short = p("d#1", " ".join(["word"] * 50))
    assert semantic.windows(short) == [short.text]


def test_long_passages_overlap_and_keep_their_heading():
    wins = semantic.windows(p("d#1", " ".join(f"w{i}" for i in range(400))))
    assert all(w.startswith("d#1\n") for w in wins)
    assert len(wins) == 3  # windows start at words 0, 120 and 240; the last one reaches word 399
    assert "w399" in wins[-1]
    assert set(wins[0].split()[1:]) & set(wins[1].split()[1:])  # consecutive windows overlap


# ---------- fusion ----------

def test_rrf_adds_one_over_k_plus_rank_from_each_list():
    fused = semantic.rrf([[2, 0, 1], [0, 2, 1]], n=3, k=60, depth=100)
    assert fused[0] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1] == pytest.approx(2 / 63)


def test_rrf_counts_only_the_top_depth_of_each_list():
    fused = semantic.rrf([[0, 1, 2]], n=3, k=60, depth=2)
    assert fused[2] == 0.0


# ---------- near-duplicates ----------

CLAUSE = words("clause")
PASSAGES = [
    p("dwelling#VII.O", CLAUSE),                     # 0
    p("general#VII.O", CLAUSE + " extra"),           # 1  near-identical to 0
    p("general#VII.G", words("notice")),             # 2
    p("rcbap#VII.O", CLAUSE),                        # 3  near-identical to 0 and 1
    p("ny#Suit", words("ny") + " " + words("shared", 20)),     # 4
    p("ca#Suit", words("ca") + " " + words("shared", 20)),     # 5  shares a little with 4: not a duplicate
]


def test_only_near_identical_text_counts_as_duplicate():
    dups = semantic.NearDuplicates(PASSAGES)
    assert set(dups.of(0)) == {1, 3}
    assert dups.of(4) == {} and dups.of(2) == {}


def test_duplicates_collapse_to_the_best_ranked_copy_by_default():
    dups = semantic.NearDuplicates(PASSAGES)
    assert semantic.dedupe([3, 0, 2, 1, 4, 5], dups, PASSAGES, routed=set()) == [3, 2, 4, 5]


def test_a_named_document_beats_a_preferred_one_which_beats_rank():
    dups = semantic.NearDuplicates(PASSAGES)
    order = [3, 0, 2, 1]
    assert semantic.dedupe(order, dups, PASSAGES, routed=set(), preferred=["general"]) == [1, 2]
    assert semantic.dedupe(order, dups, PASSAGES, routed={"dwelling"}, preferred=["general"]) == [0, 2]


def test_two_passages_of_one_document_are_never_merged():
    # B1 and B2 are both near-copies of A but different from each other: the group takes A and one of B.
    a = words("a", 100)
    docs = [p("A#1", a), p("B#1", a + " " + words("x", 5)), p("B#2", a + " " + words("y", 5))]
    dups = semantic.NearDuplicates(docs)
    assert set(dups.of(0)) == {1, 2}
    kept = semantic.dedupe([0, 1, 2], dups, docs, routed=set())
    assert kept[0] == 0 and len(kept) == 2 and kept[1] in (1, 2)


# ---------- dedupe modes and metadata ----------

def test_dedupe_modes_decide_which_pairs_merge():
    from rdagent.metadata import DocumentMeta

    meta = {
        "dwelling": DocumentMeta("dwelling", "Dwelling", "policy", "US", "homes", "2025"),
        "general": DocumentMeta("general", "General", "policy", "US", "businesses", "2025"),
        "rcbap": DocumentMeta("rcbap", "RCBAP", "policy", "US", "homes", "2025"),
        "ny": DocumentMeta("ny", "NY", "statute"), "ca": DocumentMeta("ca", "CA", "statute"),
    }
    same_scope = semantic.NearDuplicates(PASSAGES, pair=semantic.pair_rule("applicability", PASSAGES, meta))
    assert set(same_scope.of(0)) == {3}  # dwelling and rcbap both govern "homes"; general differs
    same_doc = semantic.NearDuplicates(PASSAGES, pair=semantic.pair_rule("same-doc", PASSAGES))
    assert same_doc.pairs() == 0  # no document repeats itself here
    with pytest.raises(ValueError):
        semantic.pair_rule("applicability", PASSAGES)  # needs metadata
    with pytest.raises(ValueError):
        semantic.pair_rule("sideways", PASSAGES)


def test_same_document_duplicates_merge_without_the_one_per_document_rule():
    a = words("a", 100)
    docs = [p("A#1", a), p("A#2", a + " tail"), p("B#1", words("b", 100))]
    dups = semantic.NearDuplicates(docs, pair=semantic.pair_rule("same-doc", docs))
    assert semantic.dedupe([1, 0, 2], dups, docs, routed=set(), one_per_doc=False) == [1, 2]


def test_lazy_dedupe_gives_the_same_order():
    dups = semantic.NearDuplicates(PASSAGES)
    order = [3, 0, 2, 1, 4, 5]
    lazy = semantic.dedupe(order, dups, PASSAGES, routed=set(), depth=3, lazy=True)
    assert list(lazy) == semantic.dedupe(order, dups, PASSAGES, routed=set(), depth=3)


def test_metadata_defaults_and_applicability():
    from rdagent.domain import DocumentType, Domain
    from rdagent.metadata import build_metadata

    domain = Domain(id="d", name="d", engagement="e", abstain_message="no",
                    document_types=[DocumentType(id="x", description="x", section_pattern="x")],
                    metadata_defaults={"policy": {"jurisdiction": "US", "version": "2025", "effective_from": "2025-10-01"}},
                    document_metadata={"a": {"applies_to": "homes", "access_groups": ["claims"]}})
    manifest = {"documents": [
        {"doc_id": "a", "doc_type": "policy", "title": "A", "url": "u", "sha256": "s"},
        {"doc_id": "b", "doc_type": "policy", "title": "B"},
        {"doc_id": "wl", "doc_type": "letter", "title": "L", "issued": "12/09/2025"},
    ]}
    m = build_metadata(manifest, domain)
    assert m["a"].applicability() == ("US", "homes", "2025") and m["a"].access_groups == ("claims",)
    assert m["b"].applies_to == "b"  # defaults to the document itself: never interchangeable by default
    assert m["wl"].effective_from == "2025-12-09" and m["wl"].version == "issued 2025-12-09"
    assert m["a"].effective_from == "2025-10-01" and m["a"].source_sha256 == "s"
