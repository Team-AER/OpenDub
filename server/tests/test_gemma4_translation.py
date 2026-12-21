"""translation.gemma4 sends chat completions to a configured proxy with its default model."""
from __future__ import annotations

import httpx
import pytest

from app.providers.base import REGISTRY, load_all
from app.providers.translation import openai_compatible


@pytest.mark.asyncio
async def test_gemma4_provider_routes_chat_completion_to_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_all()
    provider = REGISTRY["translation.gemma4"]({"base_url": "https://proxy.example.com/v1"})
    assert provider.meta.kind == "translation"
    assert provider.available() == (True, "configured")

    async def fake_post(client: httpx.AsyncClient, url: str, **kwargs: object) -> httpx.Response:
        assert url == "https://proxy.example.com/v1/chat/completions"
        assert kwargs["json"] == {
            "model": "google/gemma-4-12B-it-qat-w4a16-ct",
            "messages": [{"role": "user", "content": "Translate hello to French"}],
            "temperature": 0.3,
        }
        assert kwargs["headers"] == {}
        return httpx.Response(200, json={"choices": [{"message": {"content": "Bonjour"}}]})

    monkeypatch.setattr(openai_compatible, "post_with_retries", fake_post)
    async with provider._completer() as complete:
        assert await complete([{"role": "user", "content": "Translate hello to French"}]) == "Bonjour"


@pytest.mark.asyncio
async def test_proxy_uses_environment_model_without_local_fallback(monkeypatch, tmp_path):
    from app import config

    load_all()
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.yaml")
    prefix = "OPENDUB_TRANSLATION_OPENAI_COMPATIBLE_"
    monkeypatch.setenv(prefix + "BASE_URL", "https://proxy.example.com/v1/")
    monkeypatch.setenv(prefix + "MODEL", "mistral-5-nano")
    monkeypatch.delenv(prefix + "API_KEY", raising=False)
    pid = "translation.openai_compatible"

    async def fake_post(client, url, **kwargs):
        assert url == "https://proxy.example.com/v1/chat/completions"
        assert kwargs["json"]["model"] == "mistral-5-nano"
        assert kwargs["headers"] == {}
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(openai_compatible, "post_with_retries", fake_post)
    provider = REGISTRY[pid](config.provider_options(pid))
    async with provider._completer() as complete:
        assert await complete([{"role": "user", "content": "fixture"}]) == "ok"

    with pytest.raises(RuntimeError, match="endpoint and model"):
        async with REGISTRY[pid]()._completer():
            pytest.fail("an unconfigured client must not attempt local inference")
