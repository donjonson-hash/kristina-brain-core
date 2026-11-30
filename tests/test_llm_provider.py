"""B.5.2 (п.1): FailoverLLMProvider — каскад на битом JSON, Ollama 404 -> 300s."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import pytest

from kristina_brain.llm_provider import (
    FailoverLLMProvider,
    HTTPXChatCompletionsProvider,
    LLMHTTPError,
    LLMProviderError,
    MessageDict,
    OllamaChatProvider,
)


class _StubProvider:
    """Протокольный стаб: кидает заданное исключение или отдаёт заготовку."""

    def __init__(self, result: str | Exception) -> None:
        self.result = result
        self.calls = 0

    async def complete(
        self,
        messages: Sequence[MessageDict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 800,
        timeout: float | None = None,
        json_mode: bool = False,
    ) -> str:
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    async def aclose(self) -> None:
        return None


def _messages() -> list[MessageDict]:
    return [{"role": "user", "content": "hi"}]


async def test_failover_cascades_on_unparseable_json() -> None:
    """ValueError/JSONDecodeError от resp.json() -> LLMProviderError -> каскад."""
    broken = _StubProvider(ValueError("Expecting value: line 1 column 1"))
    healthy = _StubProvider("ok-from-second")
    failover = FailoverLLMProvider([broken, healthy])  # type: ignore[list-item]
    assert await failover.complete(_messages()) == "ok-from-second"
    assert broken.calls == 1
    assert healthy.calls == 1
    # первый провайдер снят с ротации на cooldown (не перманентно)
    now = time.monotonic()
    assert 0.0 < failover._disabled_until[0] - now <= 120.5


async def test_failover_all_broken_raises_llm_provider_error() -> None:
    broken = _StubProvider(LLMProviderError("down"))
    failover = FailoverLLMProvider([broken])  # type: ignore[list-item]
    with pytest.raises(LLMProviderError):
        await failover.complete(_messages())


def _make_ollama() -> OllamaChatProvider:
    prov = OllamaChatProvider(model="test-model")

    async def _boom(
        messages: Sequence[MessageDict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 800,
        timeout: float | None = None,
        json_mode: bool = False,
    ) -> str:
        raise LLMHTTPError(404, "model \"test-model\" not found")

    prov.complete = _boom  # type: ignore[method-assign]
    return prov


async def test_failover_ollama_404_gets_300s_cooldown_not_permanent() -> None:
    """Ollama 404 (модель не подтянута) восстановим: 300s, не inf."""
    ollama = _make_ollama()
    backup = _StubProvider("ok")
    failover = FailoverLLMProvider([ollama, backup])  # type: ignore[list-item]
    assert await failover.complete(_messages()) == "ok"
    now = time.monotonic()
    until = failover._disabled_until[0]
    assert until != float("inf")
    assert 0.0 < until - now <= 300.5


async def test_failover_cloud_404_stays_permanent() -> None:
    """404 облачного провайдера — по-прежнему перманентный tripping."""
    cloud = HTTPXChatCompletionsProvider(api_key="test-key", model="m")

    async def _boom(
        messages: Sequence[MessageDict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 800,
        timeout: float | None = None,
        json_mode: bool = False,
    ) -> str:
        raise LLMHTTPError(404, "no such model")

    cloud.complete = _boom  # type: ignore[method-assign]
    backup = _StubProvider("ok")
    failover = FailoverLLMProvider([cloud, backup])  # type: ignore[list-item]
    assert await failover.complete(_messages()) == "ok"
    assert failover._disabled_until[0] == float("inf")


async def test_httpx_provider_requires_api_key(monkeypatch: Any) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValueError):
        HTTPXChatCompletionsProvider()
