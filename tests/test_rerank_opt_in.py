"""The reranker whose license is unverified is never loaded without an explicit opt-in."""

import pytest

from rdagent.systems import semantic


def test_hybrid_rerank_refuses_without_opt_in(monkeypatch):
    monkeypatch.delenv(semantic.RERANK_OPT_IN, raising=False)
    with pytest.raises(RuntimeError, match="license"):
        semantic.HybridRerank(structured=None, domain="insurance")  # refused before any index or model


def test_opt_in_is_exactly_one(monkeypatch):
    monkeypatch.setenv(semantic.RERANK_OPT_IN, "yes")
    with pytest.raises(RuntimeError):
        semantic.require_rerank_opt_in()
    monkeypatch.setenv(semantic.RERANK_OPT_IN, "1")
    semantic.require_rerank_opt_in()


def test_candidates_do_not_use_the_reranker():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "evals" / "candidates"
    for path in root.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert "rerank" not in json.loads(text)["system"]
        assert semantic.RERANK_MODEL not in text
