"""The API key is read from a file outside the repository and never appears in a repr or a trace."""

from pathlib import Path

from rdagent import llm

FAKE = "sk-ant-" + "x" * 40  # not a real key


def test_key_read_from_text_file_and_hidden_from_repr(tmp_path, monkeypatch):
    f = tmp_path / "key.txt"
    f.write_text(f"some note\n{FAKE}\n", encoding="utf-8")
    for name in ("RDA_GATEWAY_URL", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(llm, "_dotenv", lambda name: "")
    monkeypatch.setenv("ANTHROPIC_API_KEY_FILE", str(f))
    cfg = llm.model_config_from_env()
    assert cfg.api_key == FAKE
    assert FAKE not in repr(cfg) and FAKE not in str(cfg)


def test_missing_key_file_error_does_not_echo_contents(tmp_path, monkeypatch):
    f = tmp_path / "key.txt"
    f.write_text("no key here, just text", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY_FILE", str(f))
    try:
        llm._key_from_file(str(f))
    except RuntimeError as e:
        assert "just text" not in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def test_recorded_traces_hold_no_key():
    root = Path(__file__).resolve().parents[1] / "results" / "frozen"
    pattern = llm._KEY
    for path in root.rglob("*.jsonl"):
        text = path.read_text(encoding="utf-8")
        assert not pattern.search(text), path.name
