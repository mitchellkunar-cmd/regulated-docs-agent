from pathlib import Path

import pytest

from rdagent.domain import load_domain
from rdagent.llm import model_config_from_env

DOMAINS = Path(__file__).resolve().parent.parent / "domains"


@pytest.mark.parametrize("name", ["fda_manufacturing", "insurance"])
def test_domain_files_load(name):
    d = load_domain(DOMAINS / f"{name}.yaml")
    assert d.id == name
    assert d.document_types and d.abstain_message.strip()


def test_cfr_section_pattern_matches_citations():
    import re

    cfr = load_domain(DOMAINS / "fda_manufacturing.yaml").document_type("cfr")
    pattern = re.compile(cfr.section_pattern)
    assert pattern.search("as required by 211.192 and 210.3(b)(4)")
    assert not pattern.search("see 820.100 and section 101.9")


def test_unknown_document_type_raises():
    with pytest.raises(KeyError):
        load_domain(DOMAINS / "insurance.yaml").document_type("cfr")


def test_gateway_routing_from_env(monkeypatch):
    monkeypatch.setenv("RDA_GATEWAY_URL", "http://localhost:8080")
    monkeypatch.setenv("RDA_GATEWAY_API_KEY", "test-key")
    cfg = model_config_from_env()
    assert cfg.via_gateway and cfg.base_url == "http://localhost:8080"


def test_gateway_without_key_fails_loudly(monkeypatch):
    monkeypatch.setenv("RDA_GATEWAY_URL", "http://localhost:8080")
    monkeypatch.delenv("RDA_GATEWAY_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="RDA_GATEWAY_API_KEY"):
        model_config_from_env()


def test_direct_mode_without_a_key_defers_to_the_sdk(monkeypatch):
    # No key in the environment: the SDK's own lookup (ANTHROPIC_AUTH_TOKEN or an `ant auth login`
    # profile) applies, so building the config must not fail here.
    monkeypatch.delenv("RDA_GATEWAY_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cfg = model_config_from_env()
    assert cfg.api_key == "" and not cfg.via_gateway and cfg.base_url is None
