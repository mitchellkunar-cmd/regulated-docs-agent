"""Phase 5 regression: when the second-pass sufficiency judge fails, the answer must not be presented
as if its completeness had been assessed. Every model reply is scripted; nothing calls a network."""

from __future__ import annotations

from tests.test_answer import NY, PASSAGES, resolver, retrieval
from tests.test_verification_pipeline import NY_CLAIM, reply, verdicts

from rdagent.answer.grounded import GroundedAnswerer
from rdagent.answer.providers import ScriptedProvider
from rdagent.answer.requirements import plan
from rdagent.answer.second_pass import SecondPass
from rdagent.answer.sufficiency import INSUFFICIENT, LIMITED, SUPPORTED
from rdagent.evals.trace import Tracer


def test_a_judge_error_downgrades_supported_to_limited_and_says_why():
    q = "What does New York require?"
    r = SecondPass(ScriptedProvider(["not json"])).judge(q, [("NY requires suit within 24 months.", ["ny"])],
                                                         {}, plan(q, ["ny"]), [])
    assert r.error and not r.assessed
    assert r.decision.outcome == LIMITED and r.decision.outcome != SUPPORTED
    assert any("not assessed" in reason for reason in r.decision.reasons)
    assert r.to_trace()["assessed"] is False


def test_a_judge_error_still_lets_the_deterministic_plan_decline():
    q = "Compare the New York and California deadlines to sue."
    r = SecondPass(ScriptedProvider(["not json"])).judge(q, [("NY requires suit within 24 months.", ["ny"])],
                                                         {}, plan(q, ["ny", "ca"]), [])
    assert r.decision.outcome == INSUFFICIENT and r.decision.abstain
    assert any("not assessed" in reason for reason in r.decision.reasons)


def test_a_successful_judge_is_marked_assessed():
    q = "What does New York require?"
    ok = {"requirements": [{"requirement": "NY deadline", "core": True, "status": "established", "claims": [0]}],
          "ambiguous": False, "conflicting": False, "extraction_issue": "", "missing_search": ""}
    r = SecondPass(ScriptedProvider([ok])).judge(q, [("NY requires suit within 24 months.", ["ny"])], {},
                                                 plan(q, ["ny"]), [])
    assert r.assessed and r.decision.outcome == SUPPORTED and r.to_trace()["assessed"] is True


def test_the_answer_text_tells_the_reader_completeness_was_not_checked():
    a = GroundedAnswerer(ScriptedProvider([reply("supported", [NY_CLAIM], answer="NY gives 24 months.")]),
                         resolver(), PASSAGES, verifier=ScriptedProvider([verdicts("supported"), "not json"]),
                         verification="semantic", second_pass=True)
    out = a.answer("What is the New York deadline to sue?", retrieval((NY, 10.0), routed=("ny",)), Tracer("t"))
    assert not out.abstained and out.outcome == LIMITED
    assert "Not checked: whether this answer is complete" in out.text
    assert out.sufficiency["second_pass"]["assessed"] is False
