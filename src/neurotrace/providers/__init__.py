"""
LLM provider configuration for neurotrace agents.

Supports Bedrock, Anthropic, OpenAI, and Gemini (via LiteLLM).
"""

from neurotrace.providers.factory import get_model, list_providers

__all__ = ["get_model", "list_providers"]
