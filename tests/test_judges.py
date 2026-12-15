"""Evaluation judges (rdagent/evals/judges.py): independence from the gate, no paid OpenAI call
without authorization, human labels never invented. No network."""

from __future__ import annotations

import pytest

from rdagent.answer.providers import ScriptedProvider
from rdagent.evals.judges import (
    AnthropicJudge,
    DeterministicJudge,
    HumanLabelJudge,
    JudgeInfo,
    OpenAIJudge,
    agreement_with_humans,
    independence,
    require_independent,
)

PASSAGE = ["Suit must be commenced within twenty-four months after the loss."]
GATE = {"family": "anthropic", "model": "claude-haiku-5-5"}


def test_independence_levels():
    assert independence(GATE, JudgeInfo("anthropic", "claude-haiku-5-5")) == "not-independent"
    assert independence(GATE, JudgeInfo("anthropic", "claude-sonnet-5-5")) == "same-family"
    assert independence(GATE, JudgeInfo("local-nli", "x")) == "independent"
    assert independence(GATE, JudgeInfo("human", "adjudicated")) == "independent"


def test_the_gate_cannot_be_the_sole_judge():
    with pytest.raises(ValueError, match="sole judge"):
        require_independent(GATE, [JudgeInfo("anthropic", "claude-haiku-5-5"),
                                   JudgeInfo("anthropic", "claude-sonnet-5-5")])
    require_independent(GATE, [JudgeInfo("anthropic", "claude-haiku-5-5"), JudgeInfo("local-nli", "x")])


def test_openai_judge_refuses_without_authorization_and_never_calls_the_transport():
    called = []
    judge = OpenAIJudge("some-model", lambda s, u, sc: called.append(1) or {"verdict": "supported"})
    with pytest.raises(PermissionError):
        judge.judge_claim("x", PASSAGE)
    assert called == []


def test_openai_judge_failure_is_uncertain_not_a_pass():
    def boom(s, u, sc):
        raise TimeoutError("slow")

    j = OpenAIJudge("m", boom, authorized=True).judge_claim("x", PASSAGE)
    assert j.verdict == "uncertain" and not j.supported


def test_anthropic_and_deterministic_judges_report_verdicts():
    a = AnthropicJudge(ScriptedProvider([{"verdict": "contradicted", "reason": "12 vs 24"}], model="claude-haiku-5-5"))
    assert a.judge_claim("Suit within 12 months.", PASSAGE).verdict == "contradicted"
    assert a.info.family == "anthropic" and a.info.prompt_sha256
    assert DeterministicJudge().judge_claim("Suit must be commenced within twenty-four months after the loss.",
                                            PASSAGE).supported


def test_human_labels_are_never_invented(tmp_path):
    f = tmp_path / "labels.csv"
    f.write_text("claim,verdict\nA,supported\nB,not_supported\nC,\n", encoding="utf-8")
    h = HumanLabelJudge(f)
    assert h.judge_claim("C", []).verdict == "uncertain"
    assert h.judge_claim("unseen", []).verdict == "uncertain"
    judge = AnthropicJudge(ScriptedProvider([{"verdict": "supported", "reason": ""},
                                             {"verdict": "supported", "reason": ""}], model="claude-haiku-5-5"))
    out = agreement_with_humans(judge, [{"claim": c, "passages": PASSAGE} for c in "ABC"], h)
    assert out["labeled"] == 2 and out["tpr"] == 1.0 and out["tnr"] == 0.0 and not out["trusted"]
