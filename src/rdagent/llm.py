"""Model client.

Every model call can be routed through the Secure Agent Platform gateway
(https://github.com/mitchellkunar-cmd/secure-agent-platform), which tokenizes sensitive values,
enforces OPA policy and audit-logs the call. The gateway speaks the Claude Messages API, so the
same client works against it or directly against Anthropic.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import anthropic


@dataclass(frozen=True)
class ModelConfig:
    model: str
    base_url: str | None
    api_key: str = field(repr=False)  # never shown by repr(), logs or tracebacks
    via_gateway: bool = False


def model_config_from_env() -> ModelConfig:
    """RDA_GATEWAY_URL routes calls through the gateway; otherwise calls go straight to Anthropic."""
    gateway = os.environ.get("RDA_GATEWAY_URL", "").strip()
    if gateway:
        key = os.environ.get("RDA_GATEWAY_API_KEY", "")
        if not key:
            raise RuntimeError("RDA_GATEWAY_URL is set but RDA_GATEWAY_API_KEY is missing")
        return ModelConfig(os.environ.get("RDA_MODEL", "claude-opus-5-5"), gateway, key, True)
    # No key in the environment: the repo's gitignored .env, then the SDK's own lookup
    # (ANTHROPIC_AUTH_TOKEN, or a profile from `ant auth login`), which fails at the first call if
    # there is no credential at all. The key is never logged or written anywhere.
    key = (os.environ.get("ANTHROPIC_API_KEY", "") or _dotenv("ANTHROPIC_API_KEY")
           or _key_from_file(os.environ.get("ANTHROPIC_API_KEY_FILE", "")))
    return ModelConfig(os.environ.get("RDA_MODEL", "claude-opus-5-5"), None, key, False)


def _dotenv(name: str) -> str:
    path = Path(__file__).resolve().parents[2] / ".env"
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == name and not key.lstrip().startswith("#"):
            return value.strip().strip('"').strip("'")
    return ""


_KEY = re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")


def _key_from_file(path: str) -> str:
    """The first Anthropic key in a text file or a Word document (ANTHROPIC_API_KEY_FILE). Only the
    key is taken; nothing from the file is logged or kept."""
    if not path:
        return ""
    file = Path(path)
    if not file.exists():
        raise RuntimeError("ANTHROPIC_API_KEY_FILE points to a file that doesn't exist")
    if file.suffix.lower() == ".docx":
        import zipfile

        with zipfile.ZipFile(file) as z:
            text = re.sub(r"<[^>]+>", "", z.read("word/document.xml").decode("utf-8", "replace"))
    else:
        text = file.read_text(encoding="utf-8", errors="replace")
    found = _KEY.search(text)
    if not found:
        raise RuntimeError("no Anthropic API key (sk-ant-...) found in ANTHROPIC_API_KEY_FILE")
    return found.group(0)


def make_client(cfg: ModelConfig) -> anthropic.Anthropic:
    if cfg.api_key:
        return anthropic.Anthropic(api_key=cfg.api_key, base_url=cfg.base_url)
    return anthropic.Anthropic(base_url=cfg.base_url)
