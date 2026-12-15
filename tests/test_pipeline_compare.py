"""Replay for the controlled comparison (scripts/pipeline_compare.py): a configuration replayed over a
recorded run must use the recorded generation, make no generation call, and keep its cost on record.
Every model reply is scripted; nothing calls a network."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from tests.test_answer import CA, NY, PASSAGES, resolver, retrieval

from rdagent.answer.grounded import GroundedAnswerer
from rdagent.answer.providers import ScriptedProvider
from rdagent.evals.trace import Tracer

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pipeline_compare.py"
spec = importlib.util.spec_from_file_location("pipeline_compare", SCRIPT)
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

R = retrieval((NY, 10.0), (CA, 9.5), routed=("ny", "ca"))
RAW = {"support": "supported", "answer": "New York allows 24 months. Every insurer pays interest.", "gaps": "",
       "claims": [{"statement": "New York allows 24 months to sue.", "quote": "commenced within twenty-four months",
                   "passage_ids": ["ny#Suit"]}]}


def recorded_run(tmp_path: Path, generate: dict, calls: list[dict]) -> Path:
    spans = [{"name": "case", "attributes": {"question": "How long to sue in New York?"}},
             {"name": "generate", "attributes": generate},
             *[{"name": "model_call", "attributes": c} for c in calls]]
    (tmp_path / "traces.jsonl").write_text(json.dumps({"case_id": "q1", "spans": spans}) + "\n", encoding="utf-8")
    return tmp_path


def semantic(verifier_script):
    return GroundedAnswerer(ScriptedProvider([]), resolver(), PASSAGES, verification="semantic",
                            verifier=ScriptedProvider(verifier_script))


def test_replay_uses_the_recorded_generation_and_makes_no_generation_call(tmp_path):
    run = recorded_run(tmp_path, {"evidence": ["ny#Suit", "ca#Suit"], "raw": RAW, "model_calls": 1},
                       [{"model": "claude-haiku-5-5", "input_tokens": 1000, "output_tokens": 200}])
    inner = semantic([{"verdicts": [{"index": 0, "verdict": "supported", "reason": ""}]},
                      {"verdicts": [{"index": 0, "verdict": "supported", "reason": ""},
                                    {"index": 1, "verdict": "not_supported", "reason": ""}]}])
    tracer = Tracer("q1")
    out = pc.ReplayAnswerer(inner, run).answer("How long to sue in New York?", R, tracer)
    assert inner.provider.prompts == []  # the answering model was never called
    assert not out.abstained and "Every insurer pays interest" not in out.text
    replayed = [s for s in tracer.spans if s.attributes.get("replayed")]
    assert replayed[1].attributes["input_tokens"] == 1000 and replayed[1].attributes["cost_usd"] > 0


def test_replay_keeps_a_reference_check_decline(tmp_path):
    run = recorded_run(tmp_path, {"abstained": True, "reason": "names '§ 999.1', not in the collection"}, [])
    out = pc.ReplayAnswerer(semantic([]), run).answer("How long to sue in New York?", R, Tracer("q1"))
    assert out.abstained


def test_replay_refuses_a_run_recorded_without_raw_output(tmp_path):
    run = recorded_run(tmp_path, {"evidence": ["ny#Suit"], "model_calls": 1}, [])
    try:
        pc.ReplayAnswerer(semantic([]), run).answer("How long to sue in New York?", R, Tracer("q1"))
    except RuntimeError as exc:
        assert "no raw generation" in str(exc)
    else:
        raise AssertionError("expected a refusal")


def test_model_calls_counts_each_verifier_and_second_pass_call():
    trace = {"spans": [{"name": "model_call", "attributes": {"model_call": True}},
                       {"name": "semantic_verify", "attributes": {"model_call": True, "verifier_calls": 4}},
                       {"name": "second_pass", "attributes": {"model_call": True, "calls": 1}},
                       {"name": "verify", "attributes": {"model_call": False}}]}
    assert pc.model_calls(trace) == 6


def test_configurations_differ_only_in_the_pipeline_options():
    base = pc.options("A", 1.0)
    for c in "BCDE":
        extra = {k: v for k, v in pc.options(c, 1.0).items() if k not in base}
        assert extra == pc.CONFIGS[c]
    assert pc.CONFIGS["A"] == {}
