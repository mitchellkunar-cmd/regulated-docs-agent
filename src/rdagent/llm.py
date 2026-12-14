"""Model client.

Every model call can be routed through the Secure Agent Platform gateway
(https://github.com/mitchellkunar-cmd/secure-agent-platform), which tokenizes sensitive values,
enforces OPA policy and audit-logs the call. The gateway speaks the Claude Messages API, so the
same client works against it or directly against Anthropic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import anthropic


@dataclass(frozen=True)
class ModelConfig:
    model: str
    base_url: str | None
    api_key: str
    via_gateway: bool


def model_config_from_env() -> ModelConfig:
    """RDA_GATEWAY_URL routes calls through the gateway; otherwise calls go straight to Anthropic."""
    gateway = os.environ.get("RDA_GATEWAY_URL", "").strip()
    if gateway:
        key = os.environ.get("RDA_GATEWAY_API_KEY", "")
        if not key:
            raise RuntimeError("RDA_GATEWAY_URL is set but RDA_GATEWAY_API_KEY is missing")
        return ModelConfig(os.environ.get("RDA_MODEL", "claude-opus-5-5"), gateway, key, True)
    # No key in the environment is fine: the SDK then uses its own lookup (ANTHROPIC_AUTH_TOKEN, or a
    # profile from `ant auth login`), and fails at the first call if there is no credential at all.
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    return ModelConfig(os.environ.get("RDA_MODEL", "claude-opus-5-5"), None, key, False)


def make_client(cfg: ModelConfig) -> anthropic.Anthropic:
    if cfg.api_key:
        return anthropic.Anthropic(api_key=cfg.api_key, base_url=cfg.base_url)
    return anthropic.Anthropic(base_url=cfg.base_url)
