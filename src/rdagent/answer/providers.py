"""Model providers behind one small interface, so answerers don't depend on where a model runs.

    AnthropicProvider   Claude through the Anthropic SDK, directly or through the Secure Agent Platform
                        gateway (rdagent/llm.py). Structured JSON output, explicit effort, bounded
                        timeout and retries, and the server-side refusal fallback.
    OllamaProvider      a model served on this machine by Ollama. No per-token cost; recorded as
                        "local/<model>".
    ScriptedProvider    canned responses, for tests. Never calls anything.

Every provider returns a Completion with token counts, so the harness can record cost per call.
Credentials are read by the SDK from the environment or an `ant auth login` profile; nothing here
reads, prints or stores a key.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from rdagent.evals.trace import LOCAL_PREFIX


class ModelError(RuntimeError):
    """A model call failed in a way the answerer should record (timeout, refusal, truncation)."""


class ModelTimeout(ModelError):
    pass


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str  # the name prices are looked up by
    stop_reason: str = "end_turn"


class ModelProvider(Protocol):
    model: str

    def config(self) -> dict[str, Any]: ...

    def complete(self, system: str, user: str, schema: dict[str, Any], max_tokens: int) -> Completion: ...


class AnthropicProvider:
    """Claude via the Messages API with a JSON-schema output format."""

    def __init__(self, model: str = "claude-opus-5-5", *, effort: str = "medium", timeout_s: float = 180.0,
                 max_retries: int = 2, fallbacks: bool = True) -> None:
        self.model, self.effort, self.timeout_s, self.max_retries = model, effort, timeout_s, max_retries
        self.fallbacks = fallbacks
        self._client = None

    def config(self) -> dict[str, Any]:
        return {"provider": "anthropic", "model": self.model, "effort": self.effort, "timeout_s": self.timeout_s,
                "max_retries": self.max_retries, "refusal_fallback": self.fallbacks}

    def client(self):
        if self._client is None:
            import anthropic

            from rdagent.llm import model_config_from_env

            cfg = model_config_from_env()
            kwargs: dict[str, Any] = {"timeout": self.timeout_s, "max_retries": self.max_retries}
            if cfg.base_url:
                kwargs["base_url"] = cfg.base_url
            if cfg.api_key:
                kwargs["api_key"] = cfg.api_key
            self._client = anthropic.Anthropic(**kwargs)  # no key given: the SDK's own lookup applies
        return self._client

    def complete(self, system: str, user: str, schema: dict[str, Any], max_tokens: int) -> Completion:
        import anthropic

        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        }
        try:
            if self.fallbacks:
                response = self.client().beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
            else:
                response = self.client().messages.create(**params)
        except anthropic.APITimeoutError as exc:
            raise ModelTimeout(f"model call timed out after {self.timeout_s}s") from exc
        except anthropic.APIConnectionError as exc:
            raise ModelError(f"could not reach the model API: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise ModelError(f"model API error {exc.status_code}: {exc.message}") from exc
        if response.stop_reason == "refusal":
            raise ModelError("the model declined the request")
        if response.stop_reason == "max_tokens":
            raise ModelError(f"the answer was cut off at max_tokens={max_tokens}")
        text = next((b.text for b in response.content if b.type == "text"), "")
        usage = response.usage
        tokens_in = (usage.input_tokens + (usage.cache_read_input_tokens or 0)
                     + (usage.cache_creation_input_tokens or 0))
        return Completion(text, tokens_in, usage.output_tokens, self.model, response.stop_reason)


class OllamaProvider:
    """A local model through Ollama's chat API, with the JSON schema as its output format."""

    def __init__(self, model: str, *, base_url: str = "http://localhost:11434", timeout_s: float = 180.0) -> None:
        self.name, self.base_url, self.timeout_s = model, base_url.rstrip("/"), timeout_s
        self.model = LOCAL_PREFIX + model

    def config(self) -> dict[str, Any]:
        return {"provider": "ollama", "model": self.model, "base_url": self.base_url, "timeout_s": self.timeout_s}

    def complete(self, system: str, user: str, schema: dict[str, Any], max_tokens: int) -> Completion:
        body = {"model": self.name, "stream": False, "format": schema,
                "options": {"temperature": 0, "num_predict": max_tokens},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        try:
            r = httpx.post(f"{self.base_url}/api/chat", json=body, timeout=self.timeout_s)
            r.raise_for_status()
        except httpx.TimeoutException as exc:
            raise ModelTimeout(f"local model timed out after {self.timeout_s}s") from exc
        except httpx.HTTPError as exc:
            raise ModelError(f"local model call failed: {exc}") from exc
        data = r.json()
        return Completion(data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0),
                          self.model, data.get("done_reason", "stop"))


class ScriptedProvider:
    """Returns prepared responses in order (a string, a dict serialized to JSON, or a function of the
    prompt). For tests; it records each prompt it was given."""

    def __init__(self, responses: list[str | dict | Callable[[str, str], str | dict]], model: str = "none") -> None:
        self.responses, self.model = list(responses), model
        self.prompts: list[tuple[str, str]] = []

    def config(self) -> dict[str, Any]:
        return {"provider": "scripted", "model": self.model}

    def complete(self, system: str, user: str, schema: dict[str, Any], max_tokens: int) -> Completion:
        self.prompts.append((system, user))
        if not self.responses:
            raise ModelError("scripted provider has no responses left")
        item = self.responses.pop(0)
        if callable(item):
            item = item(system, user)
        if isinstance(item, Exception):
            raise item
        text = json.dumps(item) if isinstance(item, dict) else item
        return Completion(text, len(system + user) // 4, len(text) // 4, self.model)


def provider_from_name(name: str, **kwargs: Any) -> ModelProvider:
    """"claude-opus-5-5" (or any Claude model id) -> Anthropic; "ollama/<model>" -> local."""
    if name.startswith("ollama/"):
        return OllamaProvider(name.removeprefix("ollama/"), **kwargs)
    return AnthropicProvider(name, **kwargs)
