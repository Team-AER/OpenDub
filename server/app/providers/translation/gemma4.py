"""Gemma 4 translation: `translation.openai_compatible` with defaults for the OpenAI-compatible
LLM proxy."""
from __future__ import annotations

from ..base import ConfigField, ProviderMeta, register
from .openai_compatible import OpenAICompatibleTranslationProvider


@register
class Gemma4TranslationProvider(OpenAICompatibleTranslationProvider):
    meta = ProviderMeta(
        id="translation.gemma4",
        kind="translation",
        name="Gemma 4 (proxy)",
        description=(
            "Translates with Gemma 4 through an OpenAI-compatible LLM proxy. Configure "
            "the proxy URL before using this provider."
        ),
        runtime="local",
        fields=[
            ConfigField(
                key="base_url",
                label="Base URL",
                type="string",
                default="",
                placeholder="https://proxy.example.com/v1",
                help="Address of the proxy's OpenAI-compatible API, ending in /v1.",
            ),
            ConfigField(
                key="model",
                label="Model",
                type="string",
                default="google/gemma-4-12B-it-qat-w4a16-ct",
                placeholder="google/gemma-4-12B-it-qat-w4a16-ct",
                help="Gemma 4 model name as the proxy lists it.",
            ),
            ConfigField(
                key="api_key",
                label="API key",
                type="secret",
                default="",
                help="Only needed if the proxy requires authentication.",
            ),
            ConfigField(
                key="temperature",
                label="Temperature",
                type="number",
                default=0.3,
                help="Sampling temperature for translation.",
            ),
        ],
    )
