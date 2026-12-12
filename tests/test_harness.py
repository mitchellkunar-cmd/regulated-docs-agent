"""The eval harness: dataset integrity, audit chain, traces, scoring, runs and the regression gate."""

import json
from pathlib import Path

import pytest
import yaml

from rdagent.evals import audit, gate
from rdagent.evals.dataset import EvalSet, build_lock, load_eval_set, load_lock, verify
from rdagent.evals.runner import run_eval
from rdagent.evals.schema import Citation, EvalCase
from rdagent.evals.scoring import score_case
from rdagent.evals.system import Answer
from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord, load_passages, text_hash

DOMAINS = ["fda_manufacturing", "insurance"]


def passage(pid: str, text: str) -> PassageRecord:
    doc, _, section = pid.partition("#")
    return PassageRecord(pid, doc, "cfr", section, "", text, text_hash(text))


def answerable(cid="q1", facts=("thoroughly investigated",), gold=("cfr#211.192",)) -> EvalCase:
    return EvalCase.model_validate({"id": cid, "domain": "d", "question": f"question {cid}?",
                                    "category": "single_doc", "gold_citations": list(gold),
                                    "required_facts": list(facts)})


def unanswerable(cid="q2") -> EvalCase:
    return EvalCase.model_validate({"id": cid, "domain": "d", "question": f"question {cid}?",
                                    "category": "not_in_corpus", "answerable": False})


# ---------- the committed eval sets ----------

@pytest.mark.parametrize("domain", DOMAINS)
def test_committed_eval_sets_verify_clean(domain):
    es = load_eval_set(domain)
    assert verify(es, load_passages(domain), load_lock(domain)) == []


def test_eval_set_size():
    total = sum(len(load_eval_set(d).cases) for d in DOMAINS)
    assert total >= 100


# ---------- dataset integrity ----------

def test_verify_catches_a_fact_that_is_not_in_the_source():
    passages = {"cfr#211.192": passage("cfr#211.192", "Failures shall be thoroughly investigated.")}
    es = EvalSet("d", Path("x"), [answerable(facts=("within 30 days",))])
    problems = verify(es, passages, build_lock(es, passages))
    assert any("required fact not found" in p for p in problems)


def test_verify_catches_a_changed_passage():
    passages = {"cfr#211.192": passage("cfr#211.192", "Failures shall be thoroughly investigated.")}
    es = EvalSet("d", Path("x"), [answerable()])
    lock = build_lock(es, passages)
    passages["cfr#211.192"] = passage("cfr#211.192", "Failures shall be thoroughly investigated, amended.")
    assert any("changed since it was locked" in p for p in verify(es, passages, lock))


def test_verify_catches_unknown_passages_and_duplicate_questions():
    passages = {"cfr#211.192": passage("cfr#211.192", "thoroughly investigated")}
    dup = answerable("q9")
    dup = dup.model_copy(update={"question": answerable().question})
    es = EvalSet("d", Path("x"), [answerable(), dup, answerable("q3", gold=("cfr#999",))])
    problems = verify(es, passages, build_lock(EvalSet("d", Path("x"), [answerable()]), passages))
    assert any("unknown passage cfr#999" in p for p in problems)
    assert any("duplicate question" in p for p in problems)


def test_verify_enforces_category_minimums():
    passages = {"cfr#211.192": passage("cfr#211.192", "thoroughly investigated")}
    es = EvalSet("d", Path("x"), [answerable(f"q{i}") for i in range(10)])
    problems = verify(es, passages, build_lock(es, passages))
    assert any("category not_in_corpus" in p for p in problems)


def test_eval_set_hash_ignores_formatting_but_not_content(tmp_path: Path):
    rows = [{"id": "q1", "question": "?", "category": "not_in_corpus", "answerable": False}]
    (tmp_path / "d.yaml").write_text(yaml.safe_dump({"domain": "d", "cases": rows}), encoding="utf-8")
    a = load_eval_set("d", tmp_path).sha256
    (tmp_path / "d.yaml").write_text(yaml.safe_dump({"domain": "d", "cases": rows}, indent=4), encoding="utf-8")
    assert load_eval_set("d", tmp_path).sha256 == a
    rows[0]["question"] = "??"
    (tmp_path / "d.yaml").write_text(yaml.safe_dump({"domain": "d", "cases": rows}), encoding="utf-8")
    assert load_eval_set("d", tmp_path).sha256 != a


# ---------- audit ledger ----------

def test_audit_chain_detects_edits_deletions_and_reordering(tmp_path: Path):
    ledger = tmp_path / "ledger.jsonl"
    for i in range(3):
        audit.append(ledger, "eval_run", {"n": i})
    entries = audit.read_ledger(ledger)
    assert audit.verify_chain(entries) == []

    edited = [dict(e) for e in entries]
    edited[1]["data"] = {"n": 99}
    assert any("contents changed" in p for p in audit.verify_chain(edited))
    assert audit.verify_chain([entries[0], entries[2]])  # deletion
    assert audit.verify_chain([entries[1], entries[0], entries[2]])  # reordering


def test_audit_refuses_to_append_to_a_broken_ledger(tmp_path: Path):
    ledger = tmp_path / "ledger.jsonl"
    audit.append(ledger, "eval_run", {"n": 1})
    ledger.write_text(ledger.read_text(encoding="utf-8").replace('"n": 1', '"n": 2'), encoding="utf-8")
    with pytest.raises(RuntimeError, match="broken"):
        audit.append(ledger, "eval_run", {"n": 3})


@pytest.mark.parametrize("ledger", [Path(__file__).resolve().parents[1] / "evals" / "audit" / "ledger.jsonl"])
def test_committed_ledger_is_intact(ledger):
    assert audit.verify_chain(audit.read_ledger(ledger)) == []


# ---------- traces ----------

def test_trace_nests_spans_and_totals_cost():
    t = Tracer("q1")
    with t.span("case"), t.span("generate") as s:
        t.record_usage(s, "claude-opus-5-5", 1_000_000, 100_000)
    root, child = t.spans
    assert child.parent_span_id == root.span_id and root.parent_span_id is None
    assert t.totals()["cost_usd"] == pytest.approx(4.0 + 2.0)
    assert t.totals()["latency_s"] >= 0


def test_trace_records_errors_and_refuses_unpriced_models():
    t = Tracer("q1")
    with pytest.raises(ValueError), t.span("case"):
        raise ValueError("boom")
    assert t.spans[0].status == "error" and t.spans[0].events[0]["name"] == "exception"
    with pytest.raises(KeyError, match="no price"), t.span("x") as s:
        t.record_usage(s, "some-unknown-model", 1, 1)


# ---------- scoring ----------

GOLD = Citation(doc_id="cfr", section="211.192")


def test_correct_answer_needs_facts_and_a_gold_citation():
    case = answerable()
    good = Answer("It must be thoroughly investigated.", [GOLD], False, [GOLD])
    assert score_case(case, good).answer_correct
    uncited = Answer("It must be thoroughly investigated.", [], False, [GOLD])
    assert not score_case(case, uncited).answer_correct
    missing = Answer("Look into it.", [GOLD], False, [GOLD])
    assert not score_case(case, missing).answer_correct


def test_unanswerable_scoring():
    assert score_case(unanswerable(), Answer("Not in the documents.", [], True)).answer_correct
    assert not score_case(unanswerable(), Answer("Probably 30 days.", [], False)).answer_correct


# ---------- runner and gate ----------

class Fake:
    """Answers q1 correctly, wrongly answers q2, and raises on q3."""

    name = "fake"

    def config(self):
        return {"model": "none"}

    def answer(self, question, tracer):
        with tracer.span("generate") as s:
            tracer.record_usage(s, "none", 0, 0)
        if "q3" in question:
            raise RuntimeError("model timeout")
        if "q2" in question:
            return Answer("30 days", [], False, [])
        return Answer("thoroughly investigated", [GOLD], False, [GOLD])


@pytest.fixture
def workspace(tmp_path: Path):
    passages_dir = tmp_path / "passages"
    passages_dir.mkdir()
    (passages_dir / "d.jsonl").write_text(json.dumps({"passage_id": "cfr#211.192"}) + "\n", encoding="utf-8")
    es = EvalSet("d", tmp_path / "d.yaml", [answerable(), unanswerable(), answerable("q3")])
    return tmp_path, passages_dir, es


def test_run_writes_an_auditable_record(workspace):
    tmp, passages_dir, es = workspace
    ledger = tmp / "ledger.jsonl"
    result = run_eval(Fake(), es, runs_dir=tmp / "runs", ledger=ledger, passages_dir=passages_dir)

    o = result.summary["overall"]
    assert o["n"] == 3 and o["errors"] == 1 and o["answer_accuracy"] == pytest.approx(0.3333)
    rows = [json.loads(x) for x in (result.run_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in rows] == ["ok", "ok", "error"]
    assert rows[2]["error"] == "RuntimeError: model timeout"

    manifest = json.loads((result.run_dir / "run.json").read_text(encoding="utf-8"))
    for name, digest in manifest["files"].items():
        assert audit.file_digest(result.run_dir / name) == digest
    entry = audit.read_ledger(ledger)[-1]
    assert entry["data"]["run_json_sha256"] == audit.file_digest(result.run_dir / "run.json")
    assert entry["data"]["eval_set_sha256"] == es.sha256
    traces = (result.run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(traces) == 3


def test_gate_compares_against_floors_and_the_promoted_baseline(workspace):
    tmp, passages_dir, es = workspace
    gates = tmp / "gates.yaml"
    gates.write_text(yaml.safe_dump({"fake": {"d": {"min": {"answer_accuracy": 0.3}, "max_regression": 0.0}}}),
                     encoding="utf-8")
    baselines, ledger = tmp / "baselines", tmp / "ledger.jsonl"
    run = run_eval(Fake(), es, runs_dir=tmp / "runs", ledger=ledger, passages_dir=passages_dir)

    problems = gate.check(run.run_dir, gates, baselines)
    assert any("raised errors" in p for p in problems) and any("no baseline" in p for p in problems)

    gate.promote(run.run_dir, "first reviewed run", ledger, baselines)
    assert audit.read_ledger(ledger)[-1]["event"] == "baseline_promoted"
    assert [p for p in gate.check(run.run_dir, gates, baselines) if "raised errors" not in p] == []

    # A worse run fails the regression check.
    es2 = EvalSet("d", es.path, [answerable(), unanswerable(), answerable("q3"), unanswerable("q4")])
    worse = run_eval(Fake(), es2, runs_dir=tmp / "runs", ledger=ledger, passages_dir=passages_dir)
    problems = gate.check(worse.run_dir, gates, baselines)
    assert any("eval set changed" in p for p in problems)
    assert any("answer_accuracy fell" in p for p in problems)


# ---------- split stability and split-aware gating ----------

def test_adding_cases_never_moves_existing_ones():
    from rdagent.evals.dataset import assign_new

    existing = {"q1": "dev", "q2": "test"}
    new = assign_new(["q1", "q2", "q3", "q4"], existing)
    assert set(new) == {"q3", "q4"} and set(new.values()) <= {"dev", "test"}
    assert assign_new(["q3", "q4"], {}) == new  # each new case's split depends only on its own id


def test_gate_keys_split_runs_separately(workspace):
    tmp, passages_dir, es = workspace
    gates = tmp / "gates.yaml"
    gates.write_text(yaml.safe_dump({"fake": {"d": {"min": {"answer_accuracy": 0.9}},
                                              "d:dev": {"min": {"answer_accuracy": 0.3}, "max_regression": 0.0}}}),
                     encoding="utf-8")
    baselines, ledger = tmp / "baselines", tmp / "ledger.jsonl"
    run = run_eval(Fake(), es, runs_dir=tmp / "runs", ledger=ledger, passages_dir=passages_dir, split="dev")
    gate.promote(run.run_dir, "dev baseline", ledger, baselines)
    assert (baselines / "fake__d__dev.json").exists() and not (baselines / "fake__d.json").exists()
    # The dev rule (floor 0.3) applies, not the full-set rule (floor 0.9).
    assert [p for p in gate.check(run.run_dir, gates, baselines) if "raised errors" not in p] == []


def test_unscored_results_are_valid_json():
    from rdagent.systems.structured import _results

    out = _results([(passage("a#1", "x"), float("inf")), (passage("a#2", "y"), float("-inf"))])
    assert [r["score"] for r in out] == ["cited", None]
    json.dumps(out, allow_nan=False)


# ---------- run comparison ----------

class Better(Fake):
    """Like Fake, but declines q2 correctly and spends tokens on a priced model."""

    name = "better"

    def answer(self, question, tracer):
        if "q2" in question:
            with tracer.span("generate") as s:
                tracer.record_usage(s, "claude-haiku-5-5", 1000, 100)
            return Answer("Not in the documents.", [], True, [])
        return super().answer(question, tracer)


def test_compare_shows_metrics_tokens_and_changed_cases(workspace):
    from rdagent.evals import compare

    tmp, passages_dir, es = workspace
    kw = {"runs_dir": tmp / "runs", "ledger": tmp / "ledger.jsonl", "passages_dir": passages_dir}
    a = compare.load_run(run_eval(Fake(), es, **kw).run_dir)
    b = compare.load_run(run_eval(Better(), es, **kw).run_dir)
    assert b["overall"]["input_tokens"] == 1000 and b["overall"]["output_tokens"] == 100
    assert compare.case_changes(a, b) == [("q2", "answer", False, True, True),
                                          ("q2", "abstention", False, True, True)]
    text = compare.render(a, b)
    assert "different system configuration" not in text  # both report {"model": "none"}
    assert "| Input tokens (total) | 0 | 1,000 | +1,000 (worse) |" in text
    assert "+ q2 answer: False -> True" in text
