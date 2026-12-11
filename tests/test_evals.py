import json
from pathlib import Path

import pytest

from rdagent.evals.judge import judge_agreement
from rdagent.evals.metrics import abstention_correct, citation_scores, percentile, recall_at_k
from rdagent.evals.report import CaseResult, markdown_table, summarize
from rdagent.evals.schema import Category, Citation, EvalCase, load_cases


def c(doc: str, section: str = "") -> Citation:
    return Citation(doc_id=doc, section=section)


# ---------- schema ----------

def test_answerable_case_requires_gold_citations():
    with pytest.raises(ValueError, match="need at least one gold citation"):
        EvalCase(id="q1", domain="d", question="?", category=Category.SINGLE_DOC)


def test_not_in_corpus_must_be_unanswerable():
    with pytest.raises(ValueError, match="answerable=false"):
        EvalCase(id="q1", domain="d", question="?", category=Category.NOT_IN_CORPUS,
                 gold_citations=[c("a", "1")])


def test_unanswerable_case_rejects_gold_citations():
    with pytest.raises(ValueError, match="must not have gold citations"):
        EvalCase(id="q1", domain="d", question="?", category=Category.NOT_IN_CORPUS,
                 answerable=False, gold_citations=[c("a", "1")])


def test_load_cases_rejects_duplicate_ids(tmp_path: Path):
    row = {"id": "q1", "domain": "d", "question": "?", "category": "not_in_corpus", "answerable": False}
    f = tmp_path / "cases.jsonl"
    f.write_text(json.dumps(row) + "\n\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case id q1"):
        load_cases(f)


def test_load_cases_reads_valid_file(tmp_path: Path):
    rows = [
        {"id": "q1", "domain": "d", "question": "?", "category": "single_doc",
         "gold_citations": [{"doc_id": "cfr-211", "section": "211.192"}]},
        {"id": "q2", "domain": "d", "question": "?", "category": "not_in_corpus", "answerable": False},
    ]
    f = tmp_path / "cases.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cases = load_cases(f)
    assert [x.id for x in cases] == ["q1", "q2"]
    assert cases[0].gold_citations[0].section == "211.192"


# ---------- metrics ----------

def test_recall_at_k_counts_only_top_k():
    gold = [c("a", "1"), c("b", "2")]
    retrieved = [c("a", "1"), c("x", "9"), c("b", "2")]
    assert recall_at_k(retrieved, gold, k=2) == 0.5
    assert recall_at_k(retrieved, gold, k=3) == 1.0


def test_recall_at_k_doc_only_ignores_section():
    assert recall_at_k([c("a", "7")], [c("a", "1")], k=1) == 0.0
    assert recall_at_k([c("a", "7")], [c("a", "1")], k=1, doc_only=True) == 1.0


def test_recall_at_k_rejects_bad_input():
    with pytest.raises(ValueError):
        recall_at_k([c("a")], [c("a")], k=0)
    with pytest.raises(ValueError):
        recall_at_k([c("a")], [], k=1)


def test_citation_scores():
    gold = [c("a", "1"), c("b", "2")]
    assert citation_scores([c("a", "1"), c("z", "9")], gold) == (0.5, 0.5)
    assert citation_scores([], gold) == (0.0, 0.0)
    assert citation_scores([], []) == (1.0, 1.0)  # correctly cited nothing
    assert citation_scores([c("a", "1")], []) == (0.0, 1.0)  # cited something it shouldn't


def test_abstention():
    assert abstention_correct(answerable=True, abstained=False)
    assert abstention_correct(answerable=False, abstained=True)
    assert not abstention_correct(answerable=False, abstained=False)
    assert not abstention_correct(answerable=True, abstained=True)


def test_percentile_nearest_rank():
    values = [float(v) for v in range(1, 21)]
    assert percentile(values, 50) == 10.0
    assert percentile(values, 95) == 19.0
    assert percentile([3.0], 95) == 3.0
    with pytest.raises(ValueError):
        percentile([], 50)


# ---------- judge validation ----------

def test_judge_agreement_reports_tpr_and_tnr():
    human = [True, True, True, True, False, False]
    judge = [True, True, True, False, False, True]
    a = judge_agreement(human, judge)
    assert a.true_positive_rate == 0.75
    assert a.true_negative_rate == 0.5
    assert not a.trusted()


def test_judge_that_passes_everything_is_not_trusted():
    a = judge_agreement([True] * 9 + [False], [True] * 10)
    assert a.true_positive_rate == 1.0 and a.true_negative_rate == 0.0
    assert not a.trusted()


def test_judge_agreement_needs_both_classes():
    with pytest.raises(ValueError):
        judge_agreement([True, True], [True, False])


# ---------- report ----------

def _r(strategy, recall, correct, latency, cost=0.01, answerable=True):
    return CaseResult("q", strategy, answerable, recall, correct, 1.0, True, latency, cost)


def test_summarize_and_table():
    results = [
        _r("vector", 1.0, True, 1.0),
        _r("vector", 0.0, False, 3.0),
        _r("vector", None, True, 2.0, answerable=False),
        _r("vectorless", 1.0, True, 4.0),
    ]
    by = {s.strategy: s for s in summarize(results)}
    assert by["vector"].n == 3
    assert by["vector"].recall_at_5 == 0.5  # unanswerable case excluded from recall
    assert by["vector"].answer_accuracy == pytest.approx(2 / 3)
    assert by["vector"].p50_latency_s == 2.0
    table = markdown_table(list(by.values()))
    assert "| vector | 3 | 50.0% |" in table
    assert table.count("\n") == 4
