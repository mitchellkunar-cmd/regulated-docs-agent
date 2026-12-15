"""Blind review tooling (scripts/review_build.py, review_adjudicate.py): automated verdicts and system
identity never reach the page; disagreements are listed, never resolved automatically."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build = _load("review_build")
adj = _load("review_adjudicate")

ROWS = [{"run": f"2026-run-hybrid(ctx-title)+grounded-insurance-dev-{k}", "split": "dev", "case_id": f"ins-0{k}",
         "answerable": "True", "question": f"Question {k}?", "gold_answer": "Gold.", "required_facts": "fact",
         "system_answer": "Answer.", "citations": "", "v1_correct": "True", "v2_correct": "False",
         "v2_reasons": "SECRET-REASON", "v2_facts": "", "human_correct": "", "human_notes": ""} for k in range(5)]


def test_page_hides_verdicts_and_system_identity():
    items, key = build.build(ROWS)
    page = build.page(items)
    for hidden in ("SECRET-REASON", "v1_correct", "v2_correct", "grounded", "ins-00"):
        assert hidden not in page
    assert set(key) == {it["id"] for it in items}
    assert key[items[0]["id"]]["v2_reasons"] == "SECRET-REASON"


def test_order_is_shuffled_reproducibly():
    a, _ = build.build(ROWS)
    b, _ = build.build(ROWS)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    assert [x["question"] for x in a] != [r["question"] for r in ROWS]


def test_merge_keeps_agreement_and_lists_every_disagreement():
    r1 = {"i1": {"correct": "correct"}, "i2": {"correct": "incorrect"}, "i3": {"correct": ""}}
    r2 = {"i1": {"correct": "correct"}, "i2": {"correct": "correct"}, "i3": {"correct": ""}}
    final, dis, stats = adj.merge(r1, r2, ["correct"])
    assert final["i1"] == {"correct": "correct"}
    assert final["i2"] == {} and final["i3"] == {}  # unresolved, never filled in automatically
    assert [d["item_id"] for d in dis] == ["i2", "i3"]
    assert stats["correct"] == {"items": 2, "blank": 1, "agree": 1, "kappa": 0.0}


def test_kappa():
    assert adj.kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert adj.kappa(["a", "a"], ["a", "a"]) is None
