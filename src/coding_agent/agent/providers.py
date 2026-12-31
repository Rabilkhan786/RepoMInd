"""Configured chat-model provider factory using LangChain ``init_chat_model``.

Checks credentials from ``SecretSettings`` without exposing key values and
never silently falls back to a different vendor or transfers code elsewhere.
"""

from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from coding_agent.config.schema import ModelConfig, SecretSettings

_SUPPORTED_PROVIDERS: dict[str, tuple[str, str]] = {
    "openai": ("openai", "openai_api_key"),
    "anthropic": ("anthropic", "anthropic_api_key"),
    "gemini": ("google_genai", "gemini"),
    "google_genai": ("google_genai", "gemini"),
    "groq": ("groq", "groq_api_key"),
    "ollama": ("ollama", "none"),
    "ollama-cloud": ("openai", "ollama_api_key"),
    "openrouter": ("openai", "openrouter_api_key"),
}

OLLAMA_CLOUD_BASE_URL = "https://ollama.com/v1"


class ProviderError(RuntimeError):
    """Raised when a configured model provider cannot be initialized safely."""


def _resolve_secret(provider: str, secrets: SecretSettings) -> str | None:
    """Look up the API key for a normalized provider without logging it."""
    if provider == "ollama":
        return None
    if provider in {"gemini", "google_genai"}:
        secret = secrets.google_api_key or secrets.gemini_api_key
    else:
        secret_attr = _SUPPORTED_PROVIDERS[provider][1]
        secret = getattr(secrets, secret_attr, None)
    return secret.get_secret_value() if secret is not None else None


def create_chat_model(model_config: ModelConfig, secrets: SecretSettings) -> BaseChatModel:
    """Initialize the explicitly configured LangChain chat model.

    Parameters
    ----------
    model_config:
        Non-secret provider, model identifier, temperature, and timeout settings.
    secrets:
        Environment-only API keys kept separate from public config and state.

    Returns
    -------
    BaseChatModel
        Configured LangChain chat model ready for ``create_agent``.

    Raises
    ------
    ProviderError
        If the provider is unsupported, its credentials are missing, or its
        integration package is not installed.
    """
    provider = model_config.provider.strip().lower()
    if provider not in _SUPPORTED_PROVIDERS:
        supported = ", ".join(sorted(_SUPPORTED_PROVIDERS))
        raise ProviderError(
            f"Unsupported model provider '{model_config.provider}'. Supported: {supported}."
        )

    langchain_provider, _ = _SUPPORTED_PROVIDERS[provider]
    api_key = _resolve_secret(provider, secrets)
    if provider != "ollama" and not api_key:
        raise ProviderError(
            f"Missing API key for provider '{provider}'. "
            "Set the provider's environment variable and retry (no automatic fallback)."
        )

    kwargs: dict[str, Any] = {
        "temperature": model_config.temperature,
        "timeout": model_config.timeout_seconds,
    }
    if provider == "openrouter":
        kwargs["api_key"] = api_key
        kwargs["base_url"] = "https://openrouter.ai/api/v1"
    elif provider == "ollama-cloud":
        kwargs["api_key"] = api_key
        kwargs["base_url"] = OLLAMA_CLOUD_BASE_URL
    elif api_key is not None:
        kwargs["api_key"] = api_key

    try:
        model = init_chat_model(
            model_config.model,
            model_provider=langchain_provider,
            **kwargs,
        )
    except ImportError as exc:
        raise ProviderError(
            f"Integration package for provider '{provider}' is not installed: {exc}"
        ) from exc
    except Exception as exc:
        raise ProviderError(
            f"Failed to initialize provider '{provider}' model '{model_config.model}': "
            f"{type(exc).__name__}"
        ) from exc

    if not isinstance(model, BaseChatModel):
        raise ProviderError(
            f"Provider '{provider}' did not return a concrete BaseChatModel instance."
        )
    return model
