"""The structured retrieval system: stemming, section lookup, document routing and diversity."""

from rdagent.domain import DocumentType, Domain
from rdagent.evals.trace import Tracer
from rdagent.ingest import PassageRecord, text_hash
from rdagent.systems.structured import StructuredRetrieval, stem


def p(pid: str, title: str, text: str) -> PassageRecord:
    doc, _, section = pid.partition("#")
    return PassageRecord(pid, doc, "x", section, title, text, text_hash(text))


PASSAGES = {x.passage_id: x for x in [
    p("21-cfr-211#211.137", "Expiration dating.", "§ 211.137 Expiration dating.\nAppropriate stability testing."),
    p("21-cfr-211#211.192", "Production record review.", "§ 211.192\nFailures shall be thoroughly investigated."),
    p("wl-acme-1#Violation 1", "Acme Widgets Inc.", "Acme Widgets Inc., Violation 1\nYour firm failed to investigate."),
    p("wl-acme-1#Conclusion", "Acme Widgets Inc.", "Acme Widgets Inc., Conclusion\nRespond within 15 working days."),
    p("wl-zeta-2#Violation 1", "Zeta Labs LLC", "Zeta Labs LLC, Violation 1\nYour firm failed to investigate."),
    p("ny#Suit", "Suit", "Suit\nNo suit unless commenced within twenty-four months."),
    p("ny#Cancellation of policy", "Cancellation of policy", "Cancellation of policy\nFive days' written notice."),
]}
DOMAIN = Domain(id="d", name="d", engagement="e", abstain_message="no",
                document_types=[DocumentType(id="x", description="x", section_pattern="x")],
                document_aliases={"ny": ["New York"]})
TITLES = {"wl-acme-1": "Acme Widgets Inc.", "wl-zeta-2": "Zeta Labs LLC", "ny": "NY", "21-cfr-211": "Part 211"}


def system(**kw) -> StructuredRetrieval:
    return StructuredRetrieval(PASSAGES, DOMAIN, TITLES, **kw)


def ids(question: str, **kw) -> list[str]:
    return [x.passage_id for x, _ in system(**kw).retrieve(question, Tracer("t"))]


def test_stem_matches_word_forms():
    assert stem("shipped") == stem("shipping")
    assert stem("cancellation") == stem("cancel")
    assert stem("investigated") == stem("investigating")
    assert stem("211.192") == "211.192"


def test_a_cited_section_comes_first():
    assert ids("Lexia was cited under 211.137(a). What does it require?")[0] == "21-cfr-211#211.137"


def test_company_names_route_to_their_letter():
    s = system()
    _, docs, _ = s.route("What did FDA find at Acme Widgets?")
    assert docs == {"wl-acme-1"}


def test_aliases_from_the_domain_file_route_and_drop_out_of_ranking():
    _, docs, phrases = system().route("How much notice to cancel a New York policy?")
    assert docs == {"ny"} and phrases == ["new york"]
    assert ids("How much notice to cancel a New York policy?")[0] == "ny#Cancellation of policy"


def test_each_named_document_gets_a_result():
    got = ids("Compare what FDA found at Acme Widgets and Zeta Labs", k=3, max_per_doc=1)
    assert {g.split("#")[0] for g in got} >= {"wl-acme-1", "wl-zeta-2"}


def test_retrieval_is_deterministic():
    assert ids("failed to investigate") == ids("failed to investigate")


def test_query_synonyms_add_document_vocabulary():
    domain = DOMAIN.model_copy(update={"query_synonyms": {"sue": ["suit"], "lab test": ["laboratory"]}})
    s = StructuredRetrieval(PASSAGES, domain, TITLES)
    assert s.query_terms("How long do we have to sue?")[-1] == stem("suit")
    # Phrases match on stems, in order, so word forms match and scattered words don't.
    assert stem("laboratory") in s.query_terms("Which lab tests are required?")
    assert stem("laboratory") not in s.query_terms("A test in the lab")
    # Nothing is added twice.
    assert s.query_terms("Can we sue? Is there a suit deadline?").count(stem("suit")) == 1


def test_query_synonyms_change_the_ranking():
    plain = [x.passage_id for x, _ in system().retrieve("How long do we have to sue?", Tracer("t"))]
    domain = DOMAIN.model_copy(update={"query_synonyms": {"sue": ["suit"]}})
    s = StructuredRetrieval(PASSAGES, domain, TITLES)
    expanded = [x.passage_id for x, _ in s.retrieve("How long do we have to sue?", Tracer("t"))]
    assert expanded[0] == "ny#Suit"
    assert plain[0] != "ny#Suit"


def test_a_stopword_only_synonym_is_rejected():
    import pytest

    domain = DOMAIN.model_copy(update={"query_synonyms": {"the": ["suit"]}})
    with pytest.raises(ValueError, match="only stopwords"):
        StructuredRetrieval(PASSAGES, domain, TITLES)
