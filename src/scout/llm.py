"""LLM access in one place: model factory, structured output with retry + fallback.

* Structured output uses Anthropic's native JSON-schema output (`method="json_schema"`), not a
  forced tool call: current Claude models reject forced `tool_choice`, and native structured
  output is constrained decoding, so the reply always parses.
* `invoke_structured` adds two layers of robustness: on a validation/parse error it retries once
  with the error fed back, then falls back to FALLBACK_MODEL if configured.
* Tests replace the whole layer with `set_backend()`, so no network is needed.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Protocol, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from scout import config

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class Backend(Protocol):
    def structured(self, schema: type[T], messages: list[BaseMessage], kind: str) -> T: ...
    def tool_model(self, tools: list[Any]) -> Any: ...


def _chat_model(model: str, max_tokens: int = 8000, effort: str | None = None):
    """Build a chat model for the configured provider (Anthropic, OpenAI or Google Gemini)."""
    provider = config.LLM_PROVIDER
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        kw: dict[str, Any] = dict(model=model, timeout=120, max_retries=2)
        if model.startswith(("gpt-5", "o")):
            # Responses API: reasoning models accept tools + reasoning effort together there.
            kw["use_responses_api"] = True
            kw["reasoning"] = {"effort": "none" if effort == "low" else "low"}
        return ChatOpenAI(**kw)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, max_output_tokens=max_tokens, timeout=120, max_retries=2)
    from langchain_anthropic import ChatAnthropic

    kwargs: dict[str, Any] = dict(
        model=model,
        max_tokens=max_tokens,
        timeout=120,
        max_retries=2,
        base_url=config.ANTHROPIC_BASE_URL,
    )
    if effort:
        kwargs["output_config"] = {"effort": effort}
    return ChatAnthropic(**kwargs)


def _structured_runnable(model_name: str, schema: type[BaseModel], effort: str | None):
    chat = _chat_model(model_name, effort=effort)
    if config.LLM_PROVIDER == "openai":
        # function calling with non-strict schemas: our models have optional fields with defaults,
        # which OpenAI's strict json_schema mode rejects. Pydantic still validates the result.
        return chat.with_structured_output(schema, method="function_calling", strict=False)
    # Anthropic: native JSON-schema output (forced tool_choice is rejected by current Claude models).
    # Gemini: native response schema.
    return chat.with_structured_output(schema, method="json_schema")


MODEL_FOR_KIND = {
    "primary": lambda: config.PRIMARY_MODEL,
    "extraction": lambda: config.EXTRACTION_MODEL,
}
EFFORT_FOR_KIND = {"primary": "medium", "extraction": "low"}


class AnthropicBackend:
    """Real backend (name kept for history): works for any configured provider."""

    def structured(self, schema: type[T], messages: list[BaseMessage], kind: str) -> T:
        model_name = MODEL_FOR_KIND.get(kind, MODEL_FOR_KIND["primary"])()
        candidates = [model_name] + ([config.FALLBACK_MODEL] if config.FALLBACK_MODEL and config.FALLBACK_MODEL != model_name else [])
        last_err: Exception | None = None
        for name in candidates:
            runnable = _structured_runnable(name, schema, EFFORT_FOR_KIND.get(kind))
            msgs = list(messages)
            for attempt in range(2):
                try:
                    result = runnable.invoke(msgs)
                    if isinstance(result, dict):
                        result = schema.model_validate(result)
                    if result is None:
                        raise ValueError("model returned no structured output")
                    return result
                except Exception as e:  # parse/validation/API errors
                    last_err = e
                    log.warning("structured output failed (model=%s attempt=%d): %s", name, attempt + 1, e)
                    msgs = list(messages) + [HumanMessage(
                        f"Your previous answer failed validation: {str(e)[:600]}. Return a corrected answer that matches the schema exactly."
                    )]
        raise RuntimeError(f"structured output failed for {schema.__name__}: {last_err}")

    def tool_model(self, tools: list[Any]):
        return _chat_model(config.PRIMARY_MODEL, max_tokens=4000, effort="low").bind_tools(tools)


_backend: Backend | None = None


def get_backend() -> Backend:
    global _backend
    if _backend is None:
        _backend = AnthropicBackend()
    return _backend


def set_backend(backend: Backend | None) -> None:
    global _backend
    _backend = backend


def invoke_structured(schema: type[T], system: str, user: str, kind: str = "primary") -> T:
    """Call the model and return a validated instance of `schema` (raises RuntimeError on total failure)."""
    return get_backend().structured(schema, [SystemMessage(system), HumanMessage(user)], kind)


def safe_structured(schema: type[T], system: str, user: str, kind: str = "primary", default: Callable[[], T] | None = None) -> tuple[T | None, str | None]:
    """Like invoke_structured but never raises: returns (result, error_message)."""
    try:
        return invoke_structured(schema, system, user, kind), None
    except Exception as e:
        return (default() if default else None), f"{schema.__name__}: {e}"
