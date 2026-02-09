"""
Model provider factory.

Creates a Strands model instance from a provider name and optional config.
Each provider is lazily imported so users only need the deps they use.
"""

from __future__ import annotations

from typing import Any, Optional


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_PROVIDERS = {
    "bedrock": {
        "package": "strands.models.bedrock",
        "class": "BedrockModel",
        "install": "strands-agents[bedrock]",
        "default_model": "anthropic.claude-sonnet-4-20250514-v1:0",
    },
    "anthropic": {
        "package": "strands.models.anthropic",
        "class": "AnthropicModel",
        "install": "strands-agents[anthropic]",
        "default_model": "claude-sonnet-4-20250514",
    },
    "openai": {
        "package": "strands.models.openai",
        "class": "OpenAIModel",
        "install": "strands-agents[openai]",
        "default_model": "gpt-4o",
    },
    "litellm": {
        "package": "strands.models.litellm",
        "class": "LiteLLMModel",
        "install": "strands-agents[litellm]",
        "default_model": "gemini/gemini-2.5-flash",
    },
    "gemini": {
        "package": "strands.models.gemini",
        "class": "GeminiModel",
        "install": "strands-agents[gemini]",
        "default_model": "gemini-2.5-flash",
    },
}


def list_providers() -> list[str]:
    """Return available provider names."""
    return list(_PROVIDERS.keys())


def get_model(
    provider: str = "bedrock",
    model_id: Optional[str] = None,
    client_args: Optional[dict[str, Any]] = None,
    params: Optional[dict[str, Any]] = None,
):
    """
    Create a Strands model instance for the given provider.

    Parameters
    ----------
    provider : str
        One of: "bedrock", "anthropic", "openai", "gemini", "litellm".
    model_id : str, optional
        Override the default model ID for this provider.
    client_args : dict, optional
        Passed to the model constructor's ``client_args`` (e.g. api_key).
    params : dict, optional
        Model parameters (e.g. temperature, max_tokens).

    Returns
    -------
    A Strands model instance ready to pass to ``Agent(model=...)``.

    Examples
    --------
    >>> model = get_model("anthropic", client_args={"api_key": "sk-..."})
    >>> model = get_model("openai", model_id="gpt-4o-mini")
    >>> model = get_model("gemini")  # uses LiteLLM under the hood
    >>> model = get_model("bedrock")  # uses AWS credentials
    """
    provider = provider.lower()
    if provider not in _PROVIDERS:
        raise ValueError(
            f"Unknown provider '{provider}'. "
            f"Choose from: {', '.join(_PROVIDERS.keys())}"
        )

    info = _PROVIDERS[provider]
    mid = model_id or info["default_model"]

    try:
        import importlib
        mod = importlib.import_module(info["package"])
        cls = getattr(mod, info["class"])
    except ImportError:
        raise ImportError(
            f"Provider '{provider}' requires: pip install '{info['install']}'"
        ) from None

    kwargs: dict[str, Any] = {"model_id": mid}
    if client_args:
        kwargs["client_args"] = client_args
    if params:
        kwargs["params"] = params

    return cls(**kwargs)
