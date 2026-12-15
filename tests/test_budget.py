"""The spending cap and the Anthropic request shape, with fake clients: nothing contacts an API."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rdagent.answer.budget import SpendingCap, SpendingCapReached, actual_usd, prices, worst_case_usd
from rdagent.answer.providers import AnthropicProvider, CappedProvider, Completion, provider_from_name

SCHEMA = {"type": "object"}


class Counting:
    model = "claude-haiku-5-5"

    def __init__(self, completion: Completion) -> None:
        self.completion, self.calls = completion, 0

    def config(self) -> dict:
        return {"provider": "fake"}

    def complete(self, system, user, schema, max_tokens) -> Completion:
        self.calls += 1
        return self.completion


def test_prices_and_cost_arithmetic():
    assert prices("claude-haiku-5-5", 10_000) == (0.10, 0.50)
    assert prices("claude-haiku-5-5", 150_000) == (0.50, 2.50)  # the long-prompt rate card
    assert prices("local/llama", 10) == (0.0, 0.0)
    # 10k each of uncached input, cache write, cache read and output at Haiku 5.5's short-prompt rates
    assert actual_usd("claude-haiku-5-5", 10_000, 10_000, 10_000, 10_000) == pytest.approx(
        (0.10 + 0.125 + 0.01 + 0.50) / 100)
    # a 300k-token prompt is billed on the long-prompt card
    assert actual_usd("claude-haiku-5-5", 300_000, 0, 0, 0) == pytest.approx(0.15)
    # 3,000 characters is taken as 1,001 tokens, billed as cache writes, plus all of max_tokens
    assert worst_case_usd("claude-haiku-5-5", 3000, 1000) == pytest.approx((1001 * 0.10 * 1.25 + 1000 * 0.50) / 1e6)


def test_cap_records_actual_spend_and_persists_across_instances(tmp_path):
    path = tmp_path / "spend.json"
    done = Completion("{}", 1200, 300, "claude-haiku-5-5", cache_write_tokens=200, cache_read_tokens=0)
    capped = CappedProvider(Counting(done), SpendingCap(2.0, path))
    capped.complete("s", "u", SCHEMA, 1000)
    expected = actual_usd("claude-haiku-5-5", 1000, 200, 0, 300)
    assert SpendingCap(2.0, path).spent() == pytest.approx(expected)
    assert SpendingCap(2.0, path).state()["calls"] == 1


def test_cap_refuses_before_calling_when_the_worst_case_would_pass_it(tmp_path):
    inner = Counting(Completion("{}", 10, 10, "claude-haiku-5-5"))
    capped = CappedProvider(inner, SpendingCap(0.001, tmp_path / "spend.json"))
    with pytest.raises(SpendingCapReached):
        capped.complete("s", "u", SCHEMA, 16_000)  # 16k output tokens could cost $0.008
    assert inner.calls == 0
    assert SpendingCap(0.001, tmp_path / "spend.json").state()["refused"] == 1


def test_provider_from_name_wraps_only_when_a_cap_is_given(tmp_path):
    assert isinstance(provider_from_name("claude-haiku-5-5"), AnthropicProvider)
    capped = provider_from_name("claude-haiku-5-5", spend_cap_usd=2.0, spend_file=str(tmp_path / "s.json"))
    assert isinstance(capped, CappedProvider) and capped.config()["spend_cap_usd"] == 2.0


class FakeMessages:
    def __init__(self, sink: dict) -> None:
        self.sink = sink

    def create(self, **kwargs):
        self.sink.update(kwargs)
        usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_creation_input_tokens=50,
                                cache_read_input_tokens=0)
        content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text='{"a": 1}')]
        return SimpleNamespace(content=content, usage=usage, stop_reason="end_turn")


def fake_client(sink: dict):
    return SimpleNamespace(messages=FakeMessages(sink), beta=SimpleNamespace(messages=FakeMessages(sink)))


@pytest.mark.parametrize(("model", "fallback"), [("claude-haiku-5-5", False), ("claude-opus-5-5", True)])
def test_request_shape_per_model(model, fallback):
    sink: dict = {}
    p = AnthropicProvider(model)
    p._client = fake_client(sink)
    done = p.complete("system", "user", SCHEMA, 4000)
    # Haiku 5.5 has no server-side refusal fallback, so the parameter isn't sent to it.
    assert ("fallbacks" in sink) is fallback
    assert "temperature" not in sink and "thinking" not in sink  # adaptive thinking, effort as the lever
    assert sink["output_config"]["effort"] == "medium"
    assert done.text == '{"a": 1}'  # read by block type: thinking blocks come first
    assert (done.input_tokens, done.cache_write_tokens) == (150, 50)


def test_key_file_reads_only_the_key_from_text_or_word(tmp_path, monkeypatch):
    import zipfile

    from rdagent.llm import _key_from_file

    fake = "sk-ant-test-" + "x" * 30  # not a real key
    docx = tmp_path / "k.docx"
    with zipfile.ZipFile(docx, "w") as z:  # Word may split text across runs
        z.writestr("word/document.xml", f"<w:p><w:r><w:t>my key: {fake[:10]}</w:t></w:r><w:r><w:t>{fake[10:]}</w:t></w:r></w:p>")
    assert _key_from_file(str(docx)) == fake
    txt = tmp_path / "k.txt"
    txt.write_text(f"notes\n{fake}\n", encoding="utf-8")
    assert _key_from_file(str(txt)) == fake
    assert _key_from_file("") == ""
    (tmp_path / "empty.txt").write_text("nothing here", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no Anthropic API key"):
        _key_from_file(str(tmp_path / "empty.txt"))
