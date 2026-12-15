"""Phase 5: validation-set intake, leakage check, sealing and role separation (scripts/validation_set.py).
The cases are test stubs that exercise the checks; no validation question is written here."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("validation_set", ROOT / "scripts" / "validation_set.py")
vs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vs)

STUB_OK = {"id": "stub-1", "question": "Stub question for the intake check about proof of loss timing in this test?",
           "category": "single_doc", "answerable": True, "expected_outcome": "answered", "strata": [],
           "gold_citations": ["sfip-general-property#VII.G"], "required_facts": ["Within 60 days after the loss"],
           "gold_answer": "stub"}


def write_set(path: Path, cases: list[dict]) -> Path:
    path.write_text(yaml.safe_dump({"domain": "insurance", "cases": cases}), encoding="utf-8")
    return path


def test_a_well_formed_stub_passes_the_case_checks():
    assert vs.case_problems([{"domain": "insurance", **STUB_OK}]) == []


def test_unknown_passages_non_verbatim_facts_and_bad_domains_are_reported():
    bad = {**STUB_OK, "id": "stub-2", "gold_citations": ["sfip-general-property#nope"]}
    para = {**STUB_OK, "id": "stub-3", "required_facts": ["sixty days from the loss"]}
    problems = vs.case_problems([{"domain": "insurance", **bad}, {"domain": "insurance", **para},
                                 {"domain": "elsewhere", **STUB_OK, "id": "stub-4"}])
    assert any("unknown passage" in p for p in problems)
    assert any("not word for word" in p for p in problems)
    assert any("unknown domain" in p for p in problems)


def test_a_copied_development_question_is_flagged_as_leakage():
    dev_q = next(q for cid, q in vs.existing_questions() if cid == "ins-002")
    problems = vs.case_problems([{"domain": "insurance", **STUB_OK, "id": "stub-5", "question": dev_q}])
    assert any("ins-002" in p and "duplicates" in p for p in problems)


def test_seal_verify_and_role_separation(tmp_path, monkeypatch):
    monkeypatch.setattr(vs, "SEALS", tmp_path / "seals")
    s = write_set(tmp_path / "set.yaml", [STUB_OK])
    prov = tmp_path / "prov.csv"
    prov.write_text("id,author,reviewer\nstub-1,Person A,Person B\n", encoding="utf-8")
    args = lambda **kw: type("A", (), {"sets": [s], "provenance": prov, **kw})
    # a validation seal is refused while intake problems remain (one stub is far below the spec's size)
    with pytest.raises(SystemExit, match="intake problem"):
        vs.cmd_seal(args(version="v1", role="validation"))
    assert vs.cmd_seal(args(version="c1", role="calibration")) == 0
    sealed = json.loads((tmp_path / "seals" / "c1.json").read_text(encoding="utf-8"))
    assert "Stub question" not in json.dumps(sealed)  # hashes only, never the text
    with pytest.raises(SystemExit, match="never overwritten"):
        vs.cmd_seal(args(version="c1", role="calibration"))
    # the same question cannot also be sealed as validation data
    monkeypatch.setattr(vs, "case_problems", lambda cases: [])
    monkeypatch.setattr(vs, "intake_problems", lambda cases, prov: [])
    with pytest.raises(SystemExit, match="must not overlap"):
        vs.cmd_seal(args(version="v2", role="validation"))
    assert vs.cmd_verify(args(version="c1")) == 0
    write_set(s, [{**STUB_OK, "gold_answer": "changed"}])
    with pytest.raises(ValueError, match="changed after it was sealed"):
        vs.cmd_verify(args(version="c1"))


def test_seal_versions_are_restricted_to_safe_names():
    with pytest.raises(SystemExit):
        vs._seal_path("../escape")
