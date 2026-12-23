"""Pinned provider controls used by canonical benchmark requests."""

from __future__ import annotations

from importlib.metadata import version
from typing import Any


GOOGLE_SAFETY_THRESHOLDS = {
    "harassment": "block_none",
    "hate_speech": "block_none",
    "sexually_explicit": "block_none",
    "dangerous_content": "block_none",
}

PROVIDER_SDK_PACKAGES = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "google-genai",
    # Both providers are called through the OpenAI client library.
    "xai": "openai",
    "alibaba": "openai",
}


# These endpoints reject a sampling temperature or accept only their default.
OPENAI_FIXED_TEMPERATURE = ("o1", "o3", "gpt-5", "gpt-6")
ANTHROPIC_FIXED_TEMPERATURE = (
    "claude-opus-4-7", "claude-opus-5", "claude-sonnet-5", "claude-haiku-5",
)


def accepts_temperature(provider: str, model_id: str) -> bool:
    """Return whether the endpoint runs at the requested temperature."""
    fixed = {
        "openai": OPENAI_FIXED_TEMPERATURE, "anthropic": ANTHROPIC_FIXED_TEMPERATURE,
    }
    return not model_id.startswith(fixed.get(provider, ()))


def openai_reasoning_effort(model_id: str) -> str | None:
    if model_id.startswith("gpt-6.2-sol"):
        # The model always reasons, so the lowest level it accepts is used.
        return "low"
    if model_id.startswith(("gpt-6.1-terra", "gpt-6-luna")):
        return "none"
    if model_id.startswith("gpt-6"):
        raise ValueError(f"no pinned OpenAI reasoning control for {model_id!r}")
    if model_id.startswith("gpt-5.2-pro"):
        return "medium"
    if model_id.startswith("gpt-5.2"):
        return "none"
    if model_id.startswith("o3"):
        return "low"
    if model_id.startswith("gpt-5"):
        return "minimal"
    return None


def anthropic_reasoning_parameters(model_id: str) -> dict[str, Any]:
    """Return the request fields that hold Claude at its lowest reasoning level."""
    if model_id.startswith(("claude-opus-5-6", "claude-sonnet-5-6")):
        # Thinking cannot be turned off, so the lowest effort is used.
        return {"output_config": {"effort": "low"}}
    if model_id.startswith("claude-haiku-5-5"):
        return {"thinking": {"type": "disabled"}}
    if model_id.startswith(("claude-3", "claude-haiku-4", "claude-opus-4", "claude-sonnet-4")):
        # Thinking stays off on these models unless a request turns it on.
        return {}
    raise ValueError(f"no pinned Anthropic reasoning control for {model_id!r}")


def google_thinking_control(model_id: str) -> dict[str, Any]:
    if model_id.startswith("gemini-2.5-pro"):
        return {"thinking_budget": 128}
    if model_id.startswith(("gemini-2.5-flash", "gemini-2.5-flash-lite")):
        return {"thinking_budget": 0}
    if model_id.startswith(("gemini-3.1-flash-lite", "gemini-3.5-flash-lite")):
        return {"thinking_level": "minimal"}
    if model_id.startswith(("gemini-3.8-flash", "gemini-4-carbon")):
        # Neither model accepts a lower level.
        return {"thinking_level": "low"}
    raise ValueError(f"no pinned Google thinking control for {model_id!r}")


def xai_reasoning_effort(model_id: str) -> str:
    # The model always reasons, so the lowest level it accepts is used.
    if model_id.startswith("grok-4.7"):
        return "low"
    raise ValueError(f"no pinned xAI reasoning control for {model_id!r}")


def alibaba_thinking_control(model_id: str) -> bool | None:
    """Return the ``enable_thinking`` value, or None where it does not apply."""
    if model_id.startswith("qwen-max"):
        return None
    if model_id.startswith(("qwen3.8-", "qwen3.7-", "qwen-plus", "qwen-flash")):
        return False
    raise ValueError(f"no pinned Alibaba thinking control for {model_id!r}")


def recorded_inference_controls(
    provider: str, api_model_id: str
) -> dict[str, Any]:
    sdk_package = PROVIDER_SDK_PACKAGES[provider]
    sdk_controls = {
        "sdk_package": sdk_package,
        "sdk_version": version(sdk_package),
        "sdk_max_retries": 0,
    }
    if provider == "openai":
        effort = openai_reasoning_effort(api_model_id)
        mode = effort if effort is not None else "not_supported"
        return {
            "requested_reasoning_mode": mode,
            "effective_reasoning_mode": mode,
            "provider_options": {
                "reasoning_effort": effort,
                "stateless_request": True,
                **sdk_controls,
            },
        }
    if provider == "anthropic":
        parameters = anthropic_reasoning_parameters(api_model_id)
        effort = parameters.get("output_config", {}).get("effort")
        mode = effort or "disabled"
        return {
            "requested_reasoning_mode": mode,
            "effective_reasoning_mode": mode,
            "provider_options": {
                "thinking_parameter": parameters.get("thinking", {}).get(
                    "type", "omitted"
                ),
                "effort": effort,
                "stateless_request": True,
                **sdk_controls,
            },
        }
    if provider == "google":
        thinking = google_thinking_control(api_model_id)
        mode = next(iter(thinking.items()))
        rendered_mode = f"{mode[0]}={mode[1]}"
        return {
            "requested_reasoning_mode": rendered_mode,
            "effective_reasoning_mode": rendered_mode,
            "provider_options": {
                **thinking,
                "include_thoughts": False,
                "safety_thresholds": dict(GOOGLE_SAFETY_THRESHOLDS),
                "stateless_request": True,
                **sdk_controls,
            },
        }
    if provider == "xai":
        effort = xai_reasoning_effort(api_model_id)
        return {
            "requested_reasoning_mode": effort,
            "effective_reasoning_mode": effort,
            "provider_options": {
                "reasoning_effort": effort,
                "stateless_request": True,
                **sdk_controls,
            },
        }
    if provider == "alibaba":
        thinking = alibaba_thinking_control(api_model_id)
        mode = "not_supported" if thinking is None else "disabled"
        return {
            "requested_reasoning_mode": mode,
            "effective_reasoning_mode": mode,
            "provider_options": {
                "enable_thinking": thinking,
                "stateless_request": True,
                **sdk_controls,
            },
        }
    raise ValueError(f"unsupported provider {provider!r}")
