"""The statute comparison finds the body inside an official page and reports differences exactly."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("resource_statutes", ROOT / "scripts" / "resource_statutes.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)

V1 = ("(a) The printed form of a policy of fire insurance, as set forth in subsection (e) hereof, shall be "
      "known and designated as the “standard fire insurance policy of the state of New York.” "
      "(b) No policy shall be issued unless it conforms. Sixty days after the loss, a proof of loss is due.")


def page(body: str) -> str:
    return ("<html><head><script>var x = 'navigation';</script><style>p{}</style></head><body>"
            "<nav>Laws of New York &rsaquo; Insurance</nav><h1>Section 3404</h1>"
            f"<div class='law'>{body}</div><footer>Disclaimer: official text</footer></body></html>")


def test_identical_after_normalization():
    official = V1.replace("“", "&ldquo;").replace("”", "&rdquo;").replace(" shall be ", " shall<br/>be ")
    ref = rs.words(V1)
    body_words = rs.words(rs.visible_text(page(official), ".html"))
    start, end = rs.locate(ref, body_words)
    assert rs.compare(ref, body_words[start:end]) == []


def test_a_changed_word_is_reported():
    official = V1.replace("Sixty days", "Ninety days")
    ref = rs.words(V1)
    body = rs.words(rs.visible_text(page(official), ".html"))
    start, end = rs.locate(ref, body)
    diffs = rs.compare(ref, body[start:end])
    assert [(d["op"], d["v1"], d["official"]) for d in diffs] == [("replace", "Sixty", "Ninety")]


def test_missing_body_is_not_located():
    assert rs.locate(rs.words(V1), rs.words("an unrelated page about something else entirely")) is None
