"""Evidence requirements, the six-outcome sufficiency policy, answer-sentence checking, and the
sufficiency development set. No network calls: model output is scripted."""

from __future__ import annotations

import yaml
from tests.test_answer import CA, NY, PASSAGES, p, resolver, retrieval

from rdagent.answer.grounded import GroundedAnswerer, checked_sentences
from rdagent.answer.providers import ScriptedProvider
from rdagent.answer.requirements import has_value, plan, value_type
from rdagent.answer.sufficiency import (
    CLARIFY,
    CONFLICTING,
    INSUFFICIENT,
    LIMITED,
    SUPPORTED,
    UNRELIABLE,
    VerifiedClaim,
    decide,
)
from rdagent.evals.dataset import EVALS, load_eval_set, load_splits, normalize, subset
from rdagent.evals.trace import Tracer
from rdagent.ingest import load_passages

# ---------- the plan ----------


def test_value_type_reads_the_question_form():
    assert value_type("How long do we have to sue?") == "duration"
    assert value_type("How much notice must the insurer give?") == "duration"
    assert value_type("What total reject limit did the batch exceed?") == "rate"
    assert value_type("How many locations did the SOP require?") == "count"
    assert value_type("What premium do we pay for Coverage C?") == "amount"
    assert value_type("How much of each lot do we keep?") == "quantity"
    assert value_type("What is the effective date of the policy?") == "date"
    assert value_type("Why did FDA cite the firm?") is None


def test_documents_are_core_only_for_an_explicit_comparison():
    assert plan("Compare the deadlines under the NY and CA policies.", ["ny", "ca"]).required_documents == ["ca", "ny"]
    assert plan("Is the deadline the same under the flood and fire policies?", ["a", "b"]).comparative
    # routing also fires on documents mentioned in passing
    assert plan("The flood regulations say the form covers it. What does it pay?", ["a", "b", "c"]).required_documents == []


def test_a_redaction_marker_is_not_a_value():
    assert not has_value("samples were taken at (b)(4) locations", "count")
    assert not has_value("kept for approximately (b)(4) before being overwritten", "duration")
    assert has_value("within twenty-four months next after inception", "duration")
    assert has_value("five days' written notice", "duration")
    assert has_value("give prompt written notice", "duration")
    assert has_value("at least twice the quantity necessary", "quantity")
    assert has_value("exceeded the 2% limit", "rate")


# ---------- the policy ----------

def vc(text, docs=("ny",), index=None):
    return VerifiedClaim(text, tuple(docs), index)


def test_no_verified_claim_is_insufficient_and_a_flagged_extraction_issue_is_unreliable():
    q = plan("Why did FDA cite the firm?")
    assert decide(q, {"support": "supported"}, [], ["text"]).outcome == INSUFFICIENT
    assert decide(q, {"support": "unsupported", "extraction_issue": "table is garbled"}, [], []).outcome == UNRELIABLE


def test_a_missing_core_value_blocks_a_definitive_answer_even_when_the_model_says_partial():
    q = plan("How many surface-sampling locations did the SOP require?")
    claims = [vc("The SOP required post-batch surface sampling at (b)(4) locations.")]
    d = decide(q, {"support": "partial", "gaps": "number of locations"}, claims, ["sampling at (b)(4) locations"])
    assert d.outcome == UNRELIABLE and d.abstain and "a count value" in d.unmet
    d2 = decide(q, {"support": "partial"}, claims, ["no redaction here"])
    assert d2.outcome == INSUFFICIENT


def test_model_core_requirements_count_only_through_verified_claims():
    q = plan("What happened at the firm?")
    model = {"support": "supported", "requirements": [
        {"requirement": "what FDA observed", "core": True, "status": "established", "claims": [0]},
        {"requirement": "the operator's name", "core": False, "status": "missing", "claims": []}]}
    assert decide(q, model, [vc("observed X", index=0)], []).outcome == SUPPORTED
    # the claim the model pointed at failed verification (index 0 not kept)
    assert decide(q, model, [vc("something else", index=1)], []).outcome == INSUFFICIENT
    model["requirements"][0]["status"] = "missing"
    assert decide(q, model, [vc("observed X", index=0)], []).outcome == INSUFFICIENT


def test_partial_with_every_core_requirement_met_is_supported_with_limitations():
    q = plan("When is a loss payable, and does the insurer pay by check?")
    model = {"support": "partial", "requirements": [
        {"requirement": "when payable", "core": True, "status": "established", "claims": [0]},
        {"requirement": "payment method", "core": False, "status": "missing", "claims": []}]}
    assert decide(q, model, [vc("payable sixty days after proof of loss", index=0)], []).outcome == LIMITED


def test_comparisons_need_every_named_document():
    q = plan("Compare the suit deadlines under the NY and CA policies.", ["ny", "ca"])
    assert decide(q, {"support": "supported"}, [vc("NY: 24 months", ("ny",))], []).outcome == INSUFFICIENT
    both = [vc("NY: 24 months", ("ny",)), vc("CA: 12 months", ("ca",))]
    assert decide(q, {"support": "conflicting"}, both, []).outcome == CONFLICTING


def test_ambiguous_questions_ask_for_clarification():
    q = plan("How long do we have to sue on our fire policy?")
    claims = [vc("NY: within twenty-four months", ("ny",)), vc("CA: within 12 months", ("ca",))]
    assert decide(q, {"support": "ambiguous"}, claims, []).outcome == CLARIFY


def test_an_ambiguous_question_asks_for_clarification_even_with_a_reading_requirement_unmet():
    q = plan("How long do we have to sue on our fire policy?")
    claims = [vc("NY: within twenty-four months", ("ny",), 0), vc("CA: within 12 months", ("ca",), 1)]
    model = {"support": "ambiguous", "requirements": [
        {"requirement": "which policy 'our' means", "core": True, "status": "unclear", "claims": []},
        {"requirement": "NY suit limit", "core": True, "status": "established", "claims": [0]}]}
    d = decide(q, model, claims, [])
    assert d.outcome == CLARIFY and not d.abstain and d.unmet == ["which policy 'our' means (unclear)"]
    # still a decline when nothing survived verification, and unreliable when the source is unreadable
    assert decide(q, model, [], []).outcome == INSUFFICIENT
    assert decide(q, {**model, "extraction_issue": "garbled table"}, claims, []).outcome == UNRELIABLE


# ---------- answer sentences ----------

def test_answer_sentences_the_claims_do_not_support_are_dropped():
    kept, dropped = checked_sentences(
        "Suit must be commenced within twenty-four months after the loss. The insurer also pays interest at 9%.",
        [NY.text])
    assert kept == ["Suit must be commenced within twenty-four months after the loss."]
    assert dropped == ["The insurer also pays interest at 9%."]


# ---------- the grounded answerer in sufficiency mode ----------

def test_grounded_sufficiency_mode_declines_a_redacted_core_value():
    letter = p("wl#V1", "Warning letter", "Violation 1\nYour SOP required post-batch surface sampling at (b)(4) locations.")
    model = {"support": "partial", "answer": "The SOP required sampling at a redacted number of locations.",
             "claims": [{"statement": "The SOP required post-batch sampling.",
                         "quote": "required post-batch surface sampling at (b)(4) locations", "passage_ids": ["wl#V1"]}],
             "gaps": "the number of locations", "extraction_issue": "the number is redacted as (b)(4)",
             "requirements": [{"requirement": "number of locations", "core": True, "status": "missing", "claims": []}]}
    a = GroundedAnswerer(ScriptedProvider([model]), resolver(), {**PASSAGES, "wl#V1": letter}, sufficiency=True)
    out = a.answer("How many sampling locations did the SOP require?", retrieval((letter, 5.0)), Tracer("t"))
    assert out.abstained and out.outcome == UNRELIABLE and out.claims == []
    assert out.sufficiency["unmet"]


def test_grounded_sufficiency_mode_answers_from_verified_sentences_only():
    model = {"support": "ambiguous",
             "answer": "New York allows twenty-four months and California allows 12 months. Most insurers waive this.",
             "claims": [{"statement": "New York allows 24 months.", "quote": "commenced within twenty-four months",
                         "passage_ids": ["ny#Suit"]},
                        {"statement": "California allows 12 months.", "quote": "commenced within 12 months",
                         "passage_ids": ["ca#Suit"]}],
             "gaps": "", "extraction_issue": "",
             "requirements": [{"requirement": "which state", "core": True, "status": "established", "claims": [0, 1]}]}
    a = GroundedAnswerer(ScriptedProvider([model]), resolver(), PASSAGES, sufficiency=True)
    out = a.answer("How long do we have to sue on our fire policy?", retrieval((NY, 10.0), (CA, 9.0)), Tracer("t"))
    assert out.outcome == CLARIFY and not out.abstained
    assert "Most insurers waive this" not in out.text
    assert out.sufficiency["answer_sentences_dropped"] == ["Most insurers waive this."]


def test_default_mode_is_unchanged_by_the_sufficiency_option():
    a = GroundedAnswerer(ScriptedProvider([]), resolver(), PASSAGES)
    assert "sufficiency" not in a.config() and a.schema["required"] == ["support", "answer", "claims", "gaps"]


# ---------- the development set ----------

def test_sufficiency_cases_are_well_formed_and_avoid_test_gold():
    cases = yaml.safe_load((EVALS / "sufficiency" / "cases.yaml").read_text(encoding="utf-8"))["cases"]
    outcomes = {SUPPORTED, LIMITED, INSUFFICIENT, CLARIFY, CONFLICTING, UNRELIABLE}
    passages = {d: load_passages(d) for d in ("fda_manufacturing", "insurance")}
    test_gold = {c.passage_id for d in passages for case in subset(load_eval_set(d), "test", load_splits()).cases
                 for c in case.gold_citations}
    assert len({c["id"] for c in cases}) == len(cases) >= 20
    for c in cases:
        assert c["expected"] in c["acceptable"] and set(c["acceptable"]) <= outcomes, c["id"]
        assert all(s in passages[c["domain"]] for s in c["sources"]), c["id"]
        assert not set(c["sources"]) & test_gold, c["id"]
        for fact in c.get("core_facts", []):
            assert any(normalize(fact) in normalize(passages[c["domain"]][s].text) for s in c["sources"]), (c["id"], fact)


def test_a_reference_to_a_cited_section_does_not_drop_a_sentence_but_an_uncited_one_does():
    text = [("Salvaging\nDrug products subjected to improper storage conditions including extremes in temperature "
            "shall not be salvaged and returned to the marketplace.")]
    s = ("Under 21 CFR 211.208, drug products subjected to improper storage conditions, including extremes "
         "in temperature, shall not be salvaged and returned to the marketplace.")
    assert checked_sentences(s, text, {"211.208"})[0] == [s]
    assert checked_sentences(s.replace("211.208", "211.94"), text, {"211.208"})[0] == []
