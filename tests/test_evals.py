from pathlib import Path

import pytest
import yaml

from rdagent.evals.judge import judge_agreement
from rdagent.evals.metrics import abstention_correct, citation_scores, percentile, recall_at_k
from rdagent.evals.report import breakdown, markdown_table, summarize
from rdagent.evals.schema import Category, Citation, EvalCase, load_cases


def c(doc: str, section: str = "") -> Citation:
    return Citation(doc_id=doc, section=section)


# ---------- schema ----------

def test_answerable_case_requires_gold_citations():
    with pytest.raises(ValueError, match="need at least one gold citation"):
        EvalCase(id="q1", domain="d", question="?", category=Category.SINGLE_DOC, required_facts=["x"])


def test_answerable_case_requires_facts():
    with pytest.raises(ValueError, match="required fact"):
        EvalCase(id="q1", domain="d", question="?", category=Category.SINGLE_DOC, gold_citations=[c("a", "1")])


def test_not_in_corpus_must_be_unanswerable():
    with pytest.raises(ValueError, match="answerable=false"):
        EvalCase(id="q1", domain="d", question="?", category=Category.NOT_IN_CORPUS,
                 gold_citations=[c("a", "1")], required_facts=["x"])


def test_unanswerable_case_rejects_gold_citations():
    with pytest.raises(ValueError, match="must not have gold citations"):
        EvalCase(id="q1", domain="d", question="?", category=Category.NOT_IN_CORPUS,
                 answerable=False, gold_citations=[c("a", "1")])


def test_multi_doc_needs_two_documents():
    with pytest.raises(ValueError, match="at least two documents"):
        EvalCase(id="q1", domain="d", question="?", category=Category.MULTI_DOC,
                 gold_citations=[c("a", "1"), c("a", "2")], required_facts=["x"])


def test_citations_parse_from_passage_ids():
    case = EvalCase.model_validate({"id": "q1", "domain": "d", "question": "?", "category": "single_doc",
                                    "gold_citations": ["21-cfr-211#211.192"], "required_facts": ["x"]})
    assert case.gold_citations[0] == c("21-cfr-211", "211.192")
    assert case.gold_citations[0].passage_id == "21-cfr-211#211.192"


def test_unknown_fields_are_rejected():
    with pytest.raises(ValueError):
        EvalCase.model_validate({"id": "q1", "domain": "d", "question": "?", "category": "not_in_corpus",
                                 "answerable": False, "gold_cites": []})


def test_load_cases_rejects_duplicate_ids(tmp_path: Path):
    row = {"id": "q1", "question": "?", "category": "not_in_corpus", "answerable": False}
    f = tmp_path / "cases.yaml"
    f.write_text(yaml.safe_dump({"domain": "d", "cases": [row, row]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case id q1"):
        load_cases(f)


def test_load_cases_reads_valid_file(tmp_path: Path):
    rows = [
        {"id": "q1", "question": "?", "category": "single_doc",
         "gold_citations": ["cfr-211#211.192"], "required_facts": ["investigated"]},
        {"id": "q2", "question": "?", "category": "not_in_corpus", "answerable": False},
    ]
    f = tmp_path / "cases.yaml"
    f.write_text(yaml.safe_dump({"domain": "d", "cases": rows}), encoding="utf-8")
    cases = load_cases(f)
    assert [x.id for x in cases] == ["q1", "q2"]
    assert cases[0].domain == "d" and cases[0].gold_citations[0].section == "211.192"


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

def _row(correct, recall, latency, category="single_doc", status="ok", cost=0.0):
    return {"category": category, "difficulty": "easy", "status": status,
            "scores": {"answer_correct": correct, "recall_at_5": recall, "doc_recall_at_5": recall,
                       "citation_precision": 1.0, "citation_recall": 1.0, "facts_covered": 1.0,
                       "abstention_correct": True},
            "totals": {"latency_s": latency, "cost_usd": cost}}


def test_summarize_and_table():
    rows = [_row(True, 1.0, 1.0), _row(False, 0.0, 3.0), _row(True, None, 2.0, "not_in_corpus")]
    s = summarize(rows)
    assert s["n"] == 3
    assert s["recall_at_5"] == 0.5  # the unanswerable case has no recall and is left out
    assert s["answer_accuracy"] == pytest.approx(0.6667)
    assert s["p50_latency_s"] == 2.0
    by = breakdown(rows, "category")
    assert set(by) == {"single_doc", "not_in_corpus"}
    table = markdown_table({"bm25": s})
    assert "| bm25 | 3 | 66.7% | 50.0% |" in table
    assert table.count(chr(10)) == 3


def test_errors_are_counted_not_dropped():
    s = summarize([_row(True, 1.0, 1.0), _row(False, 0.0, 1.0, status="error")])
    assert s["n"] == 2 and s["errors"] == 1 and s["answer_accuracy"] == 0.5
