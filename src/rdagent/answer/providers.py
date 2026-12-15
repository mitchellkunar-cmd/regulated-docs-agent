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
    cache_write_tokens: int = 0  # included in input_tokens
    cache_read_tokens: int = 0  # included in input_tokens


class ModelProvider(Protocol):
    model: str

    def config(self) -> dict[str, Any]: ...

    def complete(self, system: str, user: str, schema: dict[str, Any], max_tokens: int) -> Completion: ...


# Models with a server-side refusal fallback. Claude Haiku 5.5 has none: with fallbacks="default" a
# declined request stays declined, and a list of fallback models is rejected, so it isn't sent.
SERVER_FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1",
                          "claude-fable-5-2")


class AnthropicProvider:
    """Claude via the Messages API with a JSON-schema output format."""

    def __init__(self, model: str = "claude-opus-5-5", *, effort: str = "medium", timeout_s: float = 180.0,
                 max_retries: int = 2, fallbacks: bool | None = None) -> None:
        self.model, self.effort, self.timeout_s, self.max_retries = model, effort, timeout_s, max_retries
        self.fallbacks = model in SERVER_FALLBACK_MODELS if fallbacks is None else fallbacks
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
        text = next((b.text for b in response.content if b.type == "text"), "")  # thinking blocks come first
        usage = response.usage
        write, read = usage.cache_creation_input_tokens or 0, usage.cache_read_input_tokens or 0
        return Completion(text, usage.input_tokens + write + read, usage.output_tokens, self.model,
                          response.stop_reason, write, read)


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


class CappedProvider:
    """Wraps a provider with a hard spending cap (rdagent/answer/budget.py): a call that could take
    spend past the cap is refused before anything is sent."""

    def __init__(self, inner: ModelProvider, cap) -> None:
        self.inner, self.cap, self.model = inner, cap, inner.model

    def config(self) -> dict[str, Any]:
        return {**self.inner.config(), "spend_cap_usd": self.cap.cap_usd}

    def complete(self, system: str, user: str, schema: dict[str, Any], max_tokens: int) -> Completion:
        from rdagent.answer.budget import actual_usd, worst_case_usd

        prompt_chars = len(system) + len(user) + len(json.dumps(schema))
        rid = self.cap.reserve(worst_case_usd(self.model, prompt_chars, max_tokens), self.model)
        try:
            done = self.inner.complete(system, user, schema, max_tokens)
        except ModelError as exc:
            # a refusal or truncation was billed; a timeout or API error may have been: charge in full
            self.cap.fail(rid, sent=True, model=self.model)
            raise exc
        except BaseException:
            self.cap.fail(rid, sent=True, model=self.model)
            raise
        uncached = done.input_tokens - done.cache_write_tokens - done.cache_read_tokens
        self.cap.settle(rid, actual_usd(self.model, uncached, done.cache_write_tokens, done.cache_read_tokens,
                                        done.output_tokens), self.model)
        return done


def provider_from_name(name: str, *, spend_cap_usd: float | None = None, spend_file: str | None = None,
                       **kwargs: Any) -> ModelProvider:
    """"claude-opus-5-5" (or any Claude model id) -> Anthropic; "ollama/<model>" -> local. With
    spend_cap_usd, calls are refused once they could take spend (kept in spend_file) past the cap."""
    inner: ModelProvider
    if name.startswith("ollama/"):
        inner = OllamaProvider(name.removeprefix("ollama/"), **kwargs)
    else:
        inner = AnthropicProvider(name, **kwargs)
    if spend_cap_usd is None:
        return inner
    from rdagent.answer.budget import SpendingCap

    return CappedProvider(inner, SpendingCap.for_model(inner.model, spend_cap_usd, spend_file))
