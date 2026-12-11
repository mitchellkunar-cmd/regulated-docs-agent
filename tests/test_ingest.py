"""Parser tests on small inline samples, plus checks on the committed passage files."""

import json

import pytest

from rdagent.ingest import (
    PASSAGES,
    cfr_appendix,
    cfr_sections,
    fire_policy,
    load_passages,
    markdown_policy,
    text_hash,
    warning_letter,
)

CFR = """
<PART><SECTION><SECTNO>§ 211.192</SECTNO><SUBJECT>Production record review.</SUBJECT>
<P>All drug product production and control records ... shall be reviewed.</P></SECTION>
<SECTION><SECTNO>§ 211.208</SECTNO><SUBJECT>Drug product salvaging.</SUBJECT><P>Drug products ...</P></SECTION>
<SECTION><SECTNO>§ 210.3</SECTNO><SUBJECT>Definitions.</SUBJECT><P>Batch means ...</P></SECTION></PART>
"""

APPENDIX = """<APPENDIX><EAR>Pt. 61, App. A(2)</EAR><HD SOURCE="HED">Appendix A(2) to Part 61</HD>
<HD SOURCE="HD1">I. Agreement</HD><P>We will pay you.</P>
<HD SOURCE="HD1">VII. General Conditions</HD>
<HD SOURCE="HD2">H. Our Options After a Loss</HD><P>Options text.</P>
<HD SOURCE="HD2">I. No Benefit to Bailee</HD><P>Bailee text.</P>
<HD SOURCE="HD2">J. Loss Payment</HD><P>Payment text.</P>
<HD SOURCE="HD1">VIII. Policy Nullification</HD><HD SOURCE="HD2">A. Fraud</HD><P>Void.</P>
</APPENDIX>"""


def test_cfr_sections_keep_only_the_requested_part():
    got = list(cfr_sections(CFR, "211", "21-cfr-211"))
    assert [p.section for p in got] == ["211.192", "211.208"]
    assert got[0].passage_id == "21-cfr-211#211.192"
    assert got[0].title == "Production record review."
    assert got[0].sha256 == text_hash(got[0].text)


def test_appendix_outline_treats_lettered_i_as_a_letter_not_roman_one():
    sections = [p.section for p in cfr_appendix(APPENDIX, "Appendix A(2) to Part 61", "sfip")]
    assert sections == ["Preamble", "I", "VII.H", "VII.I", "VII.J", "VIII.A"]


def test_fire_policy_splits_on_both_heading_styles():
    ny = "(a) statute text\nFIRST PAGE OF STANDARD FIRE POLICY\nfirst page\nConcealment, fraud.  Void if...\n" \
         "Suit.  Within two years.\nTHIRD PAGE OF STANDARD FIRE POLICY\n(f) more statute\n"
    got = {p.section: p.text for p in fire_policy(ny, "ny-fire-policy")}
    assert list(got) == ["Statute", "First page", "Concealment, fraud", "Suit", "Statute, continued"]
    assert "Within two years." in got["Suit"]

    ca = "(a) adopted\nCalifornia Standard Form Fire Insurance Policy\nfirst page\nOther insurance\n" \
         "Other insurance may be prohibited.\n(b) Any amendments to this section\n"
    got = {p.section: p.text for p in fire_policy(ca, "ca-fire-policy")}
    assert list(got) == ["Statute", "First page", "Other insurance", "Statute, continued"]
    assert "Other insurance may be prohibited." in got["Other insurance"]  # a body line, not a new heading


def test_warning_letter_sections():
    text = "Recipient\nWARNING LETTER\nIntro.\n1. Your firm failed to investigate (21 CFR 211.192).\nDetail.\n" \
           "2. Your firm failed to test.\nCGMP Consultant Recommended\nHire one.\nConclusion\nRespond.\nSincerely,\nX"
    got = [p.section for p in warning_letter(text, "wl-x", "X Corp")]
    assert got == ["Header", "Introduction", "Violation 1", "Violation 2", "CGMP Consultant Recommended", "Conclusion"]


def test_markdown_policy_sections():
    md = "# Title\n\n## Declarations\n\nNamed insured.\n\n## Section 3. Coverage\n\n### 3.1 Causes\n\nAll risks.\n"
    got = [(p.section, p.title) for p in markdown_policy(md, "syn")]
    assert got == [("Declarations", ""), ("3.1", "Causes")]


@pytest.mark.parametrize("domain", ["fda_manufacturing", "insurance"])
def test_committed_passages_are_unique_and_hashed(domain):
    lines = (PASSAGES / f"{domain}.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert len({r["passage_id"] for r in records}) == len(records)
    assert all(r["sha256"] == text_hash(r["text"]) for r in records)
    assert len(load_passages(domain)) == len(records)


def test_salvage_section_is_the_regulation_not_the_table_of_contents():
    text = load_passages("fda_manufacturing")["21-cfr-211#211.208"].text
    assert "natural disasters, fires, accidents, or equipment failures" in text
