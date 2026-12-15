"""Semantic verification pipeline, second-pass sufficiency, escalation, and their integration in the
grounded answerer (configurations B-E). Every model reply is scripted; nothing calls a network."""

from __future__ import annotations

import pytest
from tests.test_answer import CA, NY, PASSAGES, SALVAGE, resolver, retrieval

from rdagent.answer.grounded import GroundedAnswerer
from rdagent.answer.modality import modality, signals
from rdagent.answer.providers import ScriptedProvider
from rdagent.answer.requirements import plan
from rdagent.answer.routing import Escalation
from rdagent.answer.second_pass import SecondPass
from rdagent.answer.verification import Item, SemanticBackend, Usage, VerificationPipeline
from rdagent.evals.trace import Tracer

R = retrieval((NY, 10.0), (CA, 9.5), routed=("ny", "ca"))
TEXTS = {p.passage_id: f"{p.title}\n{p.text}" for p in PASSAGES.values()}
NY_CLAIM = {"statement": "New York allows 24 months to sue.", "quote": "commenced within twenty-four months",
            "passage_ids": ["ny#Suit"]}
CA_CLAIM = {"statement": "California allows 12 months to sue.", "quote": "commenced within 12 months",
            "passage_ids": ["ca#Suit"]}


def reply(support="supported", claims=(), answer="Answer.", gaps=""):
    return {"support": support, "answer": answer, "claims": list(claims), "gaps": gaps}


def verdicts(*vs):
    return {"verdicts": [{"index": k, "verdict": v, "reason": ""} for k, v in enumerate(vs)]}


# ---------- modality signals ----------

def test_modality_categories_read_prohibitions_before_permissions():
    assert modality("Drug products shall not be salvaged.") == "prohibited"
    assert modality("The firm may not ship.") == "prohibited"
    assert modality("Records must be kept.") == "required"
    assert modality("Records may be kept.") == "permitted"
    assert modality("Records should be kept.") == "recommended"


def test_signals_flag_a_weakened_obligation_and_a_dropped_exception_but_not_a_faithful_paraphrase():
    src = ["Records shall be retained for 1 year unless the batch is exempt."]
    kinds = {s.kind for s in signals("Records may be retained for 1 year.", src)}
    assert kinds == {"modality", "exception"}
    assert signals("Records are required to be retained for 1 year unless the batch is exempt.", src) == []


# ---------- the pipeline ----------

def pipeline(script, mode="batched", repair=None):
    return VerificationPipeline(SemanticBackend(ScriptedProvider(script), mode), repair_provider=repair)


def test_deterministic_stages_reject_before_any_model_call():
    data = reply(claims=[
        {"statement": "x", "quote": "commenced within twenty-four months", "passage_ids": ["made-up#1"]},  # repointed
        {"statement": "y", "quote": "not in any passage", "passage_ids": ["ny#Suit"]},
        {"statement": "New York allows 36 months.", "quote": "commenced within twenty-four months",
         "passage_ids": ["ny#Suit"]},
    ], answer="")
    res = pipeline([verdicts("supported")]).run(data, [NY, CA], TEXTS)
    stages = [(c.status, c.stage) for c in res.claims]
    assert stages == [("kept", ""), ("rejected", "quote"), ("rejected", "values")]
    assert res.usage.calls == 1  # one batched call for the one claim that reached step 5


def test_lexical_term_coverage_is_a_signal_not_a_rejection():
    para = {"statement": "Under the rules there, any lawsuit against the insurer has to be brought by the policyholder no later than twenty-four months after the damage began.",
            "quote": "commenced within twenty-four months", "passage_ids": ["ny#Suit"]}
    res = pipeline([verdicts("supported")]).run(reply(claims=[para], answer=""), [NY], TEXTS)
    assert res.claims[0].status == "kept" and res.claims[0].lexical_coverage_ok is False


def test_semantic_rejection_and_sentence_reconstruction():
    data = reply(claims=[NY_CLAIM, CA_CLAIM], answer="New York allows 24 months. Every insurer pays interest.")
    res = pipeline([verdicts("supported", "contradicted"), verdicts("supported", "not_supported")]).run(
        data, [NY, CA], TEXTS)
    assert [c.status for c in res.claims] == ["kept", "rejected"] and res.claims[1].stage == "semantic"
    assert res.sentences_kept == ["New York allows 24 months."]
    assert res.sentences_dropped[0]["sentence"] == "Every insurer pays interest."


@pytest.mark.parametrize("mode", ["individual", "parallel"])
def test_per_claim_modes_make_one_call_per_item(mode):
    one = {"verdict": "supported", "reason": ""}
    res = pipeline([one, one, one, one], mode).run(reply(claims=[NY_CLAIM, CA_CLAIM], answer="A. B."), [NY, CA], TEXTS)
    assert res.usage.calls == 4 and len(res.kept) == 2 and len(res.sentences_kept) == 2


def test_signals_reach_the_verifier_as_notes():
    seen = {}

    def capture(system, user):
        seen["user"] = user
        return verdicts("not_supported")

    weak = {"statement": "No suit may be brought after 12 months.", "quote": "commenced within 12 months",
            "passage_ids": ["ca#Suit"]}
    backend = SemanticBackend(ScriptedProvider([capture]), "batched")
    backend.verify([Item(weak["statement"], ["ca#Suit"], signals(weak["statement"], [TEXTS["ca#Suit"]]))], TEXTS,
                   Usage())
    assert "<passage" in seen["user"] and "<claim>" in seen["user"]


def test_repair_restates_a_rejected_claim_once_and_reverifies_it():
    bad = {"statement": "California allows 18 months to sue.", "quote": "commenced within 12 months",
           "passage_ids": ["ca#Suit"]}
    repair = ScriptedProvider([{"statement": "California allows 12 months to sue."}])
    res = pipeline([verdicts("supported")], repair=repair).run(reply(claims=[bad], answer=""), [CA], TEXTS)
    kept = res.kept
    assert len(kept) == 1 and kept[0].repaired_from == bad["statement"]


def test_a_verifier_error_fails_closed():
    res = pipeline(["not json"]).run(reply(claims=[NY_CLAIM], answer=""), [NY], TEXTS)
    assert res.kept == []


# ---------- the second pass ----------

def sp(reqs, **kw):
    return {"requirements": reqs, "ambiguous": False, "conflicting": False, "extraction_issue": "",
            "missing_search": "", **kw}


def test_second_pass_declines_only_on_a_core_requirement():
    q = "How long do we have to sue under the New York policy?"
    claims = [("New York allows 24 months to sue.", ["ny"])]
    core_missing = SecondPass(ScriptedProvider([sp([{"requirement": "deadline", "core": True, "status": "missing",
                                                     "claims": []}], missing_search="suit deadline")]))
    r = core_missing.judge(q, claims, {}, plan(q, ["ny"]), [])
    assert r.decision.abstain and r.missing_search == "suit deadline"
    secondary = SecondPass(ScriptedProvider([sp([
        {"requirement": "deadline", "core": True, "status": "established", "claims": [0]},
        {"requirement": "how to file", "core": False, "status": "missing", "claims": []}])]))
    r = secondary.judge(q, claims, {}, plan(q, ["ny"]), [])
    assert r.decision.outcome == "supported_with_limitations" and not r.decision.abstain


def test_second_pass_keeps_the_deterministic_value_requirement():
    q = "How many months do we have to sue?"
    claims = [("A suit must follow the policy's requirements.", ["ny"])]
    r = SecondPass(ScriptedProvider([sp([{"requirement": "x", "core": True, "status": "established",
                                          "claims": [0]}])])).judge(q, claims, {}, plan(q, ["ny"]), [])
    assert r.decision.abstain  # no verified claim states a duration


def test_second_pass_error_falls_back_to_the_deterministic_plan():
    q = "What does New York require?"
    r = SecondPass(ScriptedProvider(["oops"])).judge(q, [("NY requires suit within 24 months.", ["ny"])], {},
                                                     plan(q, ["ny"]), [])
    assert not r.decision.abstain and r.error


# ---------- integration in the grounded answerer ----------

def answerer(main, verifier, **kw):
    return GroundedAnswerer(ScriptedProvider(main), resolver(), PASSAGES, verifier=ScriptedProvider(verifier), **kw)


def test_default_configuration_is_unchanged_and_needs_no_verifier():
    a = GroundedAnswerer(ScriptedProvider([]), resolver(), PASSAGES)
    assert "verification" not in a.config() and "second_pass" not in a.config()
    with pytest.raises(ValueError):
        GroundedAnswerer(ScriptedProvider([]), resolver(), PASSAGES, verification="semantic")


def test_configuration_b_shows_only_verified_material():
    a = answerer([reply("conflicting", [NY_CLAIM, CA_CLAIM], answer="NY gives 24 months. Texas gives 6.")],
                 [verdicts("supported", "supported"), verdicts("supported", "not_supported")],
                 verification="semantic")
    out = a.answer("Compare the deadlines to sue.", R, Tracer("t"))
    assert not out.abstained and "NY gives 24 months." in out.text and "Texas" not in out.text
    assert out.sufficiency["verification"]["verifier_calls"] == 2


def test_configuration_d_declines_when_a_compared_document_has_no_verified_claim():
    a = answerer([reply("supported", [NY_CLAIM], answer="NY gives 24 months.")],
                 [verdicts("supported"), verdicts("supported"),
                  sp([{"requirement": "CA deadline", "core": True, "status": "missing", "claims": []}])],
                 verification="semantic", second_pass=True)
    out = a.answer("Compare the New York and California deadlines to sue.", R, Tracer("t"))
    assert out.abstained and out.outcome == "insufficient_evidence"


def test_configuration_e_follows_up_once_and_recovers():
    first = reply("supported", [NY_CLAIM], answer="NY gives 24 months.")
    second = reply("conflicting", [NY_CLAIM, CA_CLAIM], answer="NY gives 24 months. CA gives 12 months.")
    missing = sp([{"requirement": "CA deadline", "core": True, "status": "missing", "claims": []}],
                 missing_search="California suit deadline")
    ok = sp([{"requirement": "NY deadline", "core": True, "status": "established", "claims": [0]},
             {"requirement": "CA deadline", "core": True, "status": "established", "claims": [1]}], conflicting=True)
    a = answerer([first, second],
                 [verdicts("supported"), verdicts("supported"), missing,
                  verdicts("supported", "supported"), verdicts("supported", "supported"), ok],
                 verification="semantic", second_pass=True, second_pass_follow_up=True, repair=True)
    searched = []

    def search(q):
        searched.append(q)
        return retrieval((CA, 5.0))

    only_ny = retrieval((NY, 10.0), routed=("ny", "ca"))
    out = a.answer("Compare the New York and California deadlines to sue.", only_ny, Tracer("t"), search=search)
    assert searched == ["California suit deadline"]
    assert not out.abstained and out.outcome == "conflicting_evidence"
    assert {c.passage_id for c in out.citations} == {"ny#Suit", "ca#Suit"}


def test_escalation_regenerates_with_the_stronger_model_when_the_small_one_declines():
    strong = ScriptedProvider([reply("supported", [NY_CLAIM], answer="NY gives 24 months.")])
    strong.model = "claude-sonnet-5-5"
    a = answerer([reply("unsupported", [], answer="")], [verdicts("supported"), verdicts("supported")],
                 verification="semantic", escalation=Escalation(strong, ["declined"]))
    out = a.answer("How long to sue in New York?", R, Tracer("t"))
    assert not out.abstained and out.sufficiency["escalated"]["reasons"] == ["declined"]
    assert "escalation" in a.config()


def test_escalation_does_nothing_when_no_trigger_fires():
    strong = ScriptedProvider([])
    a = answerer([reply("supported", [NY_CLAIM], answer="NY gives 24 months.")],
                 [verdicts("supported"), verdicts("supported")],
                 verification="semantic", escalation=Escalation(strong, ["declined", "conflicting"]))
    out = a.answer("How long to sue in New York?", R, Tracer("t"))
    assert not out.abstained and "escalated" not in out.sufficiency


def test_unknown_triggers_are_refused():
    with pytest.raises(ValueError):
        Escalation(ScriptedProvider([]), ["vibes"])


def test_salvage_fixture_is_available():
    assert SALVAGE.passage_id in PASSAGES
