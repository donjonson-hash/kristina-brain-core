"""
Унифицированный асинхронный контракт LLMProvider (v1.6 Cascade-Ready):
1. HTTPXChatCompletionsProvider — облачные OpenAI-совместимые API (OpenRouter Qwen4, DeepSeek, OpenAI, vLLM)
   с управлением reasoning={"enabled": False}, очисткой <think> и поддержкой response_format={"type": "json_object"}.
2. OllamaChatProvider — нативный local-first / RunPod-tunnel провайдер Ollama (/api/chat) с поддержкой
   think=False и строгой грамматики format="json".
3. FailoverLLMProvider + build_cascade_llm_provider_from_env — 3-уровневый отказоустойчивый каскад
   (RunPod SSH-туннель -> OpenRouter qwen/qwen4-35b-a3b -> DeepSeek) с Circuit Breaker.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import httpx

logger = logging.getLogger(__name__)

MessageDict = dict[str, str]
_THINK_TAG_RE = re.compile(r"^\s*<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)


def strip_think_blocks(text: str) -> str:
    if "<think>" in text.lower():
        return _THINK_TAG_RE.sub("", text).strip()
    return text


class LLMProviderError(RuntimeError):
    """Типизированная ошибка провайдера LLM (не маскируется разговорным текстом)."""


class LLMHTTPError(LLMProviderError):
    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail[:300]
        super().__init__(f"LLM HTTP {status_code}: {self.detail}")


class LLMTimeoutError(LLMProviderError):
    """Превышен лимит ожидания ответа LLM."""


@runtime_checkable
class LLMProvider(Protocol):
    """Протокол BYO-LLM для ядра мозга агента."""

    async def complete(
        self,
        messages: Sequence[MessageDict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 800,
        timeout: float | None = None,
        json_mode: bool = False,
    ) -> str: ...

    async def aclose(self) -> None: ...


class HTTPXChatCompletionsProvider:
    """Облачный OpenAI-совместимый провайдер (OpenRouter, DeepSeek, OpenAI, vLLM)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        total_timeout: float = 25.0,
        connect_timeout: float = 5.0,
        max_connections: int = 20,
        disable_reasoning: bool | None = None,
    ) -> None:
        self._cascade: FailoverLLMProvider | None = None
        is_default_invocation = (
            api_key is None
            and base_url == "https://api.deepseek.com/v1"
            and model == "deepseek-chat"
            and disable_reasoning is None
        )
        if is_default_invocation and os.getenv("KRISTINA_LLM_CASCADE", "").strip().lower() in ("1", "true", "yes", "on"):
            self._cascade = build_cascade_llm_provider_from_env()
            self._api_key = "cascade"
            self.endpoint = "cascade://runpod->openrouter->deepseek"
            self.model = os.getenv("KRISTINA_OPENROUTER_MODEL", "qwen/qwen4-35b-a3b")
            self.disable_reasoning = True
            self.default_timeout = httpx.Timeout(total_timeout, connect=connect_timeout)
            self._client: httpx.AsyncClient | None = None
            logger.info("HTTPXChatCompletionsProvider running in 3-tier cascade mode (%d providers)", len(self._cascade.providers))
            return

        resolved_key: str | None = None
        if api_key:
            resolved_key = api_key
        elif "openrouter.ai" in base_url.lower():
            resolved_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY")
        else:
            resolved_key = os.getenv("DEEPSEEK_API_KEY")

        if not resolved_key:
            raise ValueError("API key is required (pass api_key or set OPENROUTER_API_KEY / DEEPSEEK_API_KEY)")

        self._api_key = resolved_key
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        if disable_reasoning is None:
            self.disable_reasoning = "qwen4" in model.lower() or "qwen3" in model.lower()
        else:
            self.disable_reasoning = bool(disable_reasoning)

        self.default_timeout = httpx.Timeout(total_timeout, connect=connect_timeout)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if "openrouter.ai" in self.endpoint.lower():
            headers["X-Title"] = "Kristina Brain Engine"

        self._client = httpx.AsyncClient(
            headers=headers,
            timeout=self.default_timeout,
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=10),
        )
        logger.info(
            "Initialized HTTPXChatCompletionsProvider (model=%s, disable_reasoning=%s, key_len=%d)",
            self.model,
            self.disable_reasoning,
            len(self._api_key),
        )

    def __repr__(self) -> str:
        return (
            f"HTTPXChatCompletionsProvider(model={self.model!r}, endpoint={self.endpoint!r}, api_key='***REDACTED***')"
        )

    async def complete(
        self,
        messages: Sequence[MessageDict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 800,
        timeout: float | None = None,
        json_mode: bool = False,
    ) -> str:
        if self._cascade is not None:
            return await self._cascade.complete(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                json_mode=json_mode,
            )

        assert self._client is not None
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.disable_reasoning and "openrouter.ai" in self.endpoint.lower():
            payload["reasoning"] = {"enabled": False}

        req_timeout = (
            httpx.Timeout(timeout, connect=self.default_timeout.connect)
            if timeout is not None
            else self.default_timeout
        )
        try:
            resp = await self._client.post(self.endpoint, json=payload, timeout=req_timeout)
            # response_format_fallback_added
            if resp.status_code == 400 and "reasoning" in payload and "reasoning" in resp.text.lower():
                payload.pop("reasoning", None)
                resp = await self._client.post(self.endpoint, json=payload, timeout=req_timeout)
            if resp.status_code == 400 and "response_format" in payload and (
                "response_format" in resp.text.lower() or "json_object" in resp.text.lower()
            ):
                payload.pop("response_format", None)
                resp = await self._client.post(self.endpoint, json=payload, timeout=req_timeout)

            if resp.status_code != 200:
                raise LLMHTTPError(resp.status_code, resp.text)
            try:
                body = resp.json()
            except ValueError as exc:
                raise LLMProviderError(f"LLM response is not valid JSON: {exc}") from exc
            choices = body.get("choices") or []
            if not choices or "message" not in choices[0]:
                raise LLMProviderError("Invalid completion response: missing choices[0].message")
            content = choices[0]["message"].get("content")
            if not isinstance(content, str):
                raise LLMProviderError("Invalid completion response: content is not a string")
            cleaned = strip_think_blocks(content) if self.disable_reasoning else content
            if not cleaned.strip():
                raise LLMProviderError("Empty completion content returned by provider")
            return cleaned
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"LLM request timed out ({self.model})") from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(f"LLM transport error: {exc}") from exc

    async def aclose(self) -> None:
        if self._cascade is not None:
            await self._cascade.aclose()
        if self._client is not None:
            await self._client.aclose()


class OllamaChatProvider:
    """
    Нативный провайдер Ollama (/api/chat) для локальных и RunPod-туннельных моделей (Qwen4, Qwen3, Llama).
    - Передаёт `think: False` на уровне движка Ollama, убирая холостой прогон <think>.
    - Включает строгую грамматику `format: "json"` при `json_mode=True`.
    """

    def __init__(
        self,
        *,
        model: str = "qwen4-35b-a3b-q4ks",
        host: str = "http://127.0.0.1:11434",
        think: bool = False,
        keep_alive: str | None = "15m",
        total_timeout: float = 25.0,
        connect_timeout: float = 0.8,
    ) -> None:
        self.model = model
        self.endpoint = f"{host.rstrip('/')}/api/chat"
        self.think = think
        self.keep_alive = keep_alive
        self.default_timeout = httpx.Timeout(total_timeout, connect=connect_timeout)
        self._client = httpx.AsyncClient(
            headers={"Content-Type": "application/json"},
            timeout=self.default_timeout,
        )
        logger.info("Initialized OllamaChatProvider (model=%s, host=%s, think=%s)", self.model, host, self.think)

    def __repr__(self) -> str:
        return f"OllamaChatProvider(model={self.model!r}, endpoint={self.endpoint!r}, think={self.think!r})"

    async def complete(
        self,
        messages: Sequence[MessageDict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 800,
        timeout: float | None = None,
        json_mode: bool = False,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
            "think": self.think,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive

        req_timeout = (
            httpx.Timeout(timeout, connect=self.default_timeout.connect)
            if timeout is not None
            else self.default_timeout
        )
        try:
            resp = await self._client.post(self.endpoint, json=payload, timeout=req_timeout)
            if resp.status_code == 400 and "think" in resp.text.lower():
                payload.pop("think", None)
                resp = await self._client.post(self.endpoint, json=payload, timeout=req_timeout)

            if resp.status_code != 200:
                raise LLMHTTPError(resp.status_code, resp.text)

            try:
                body = resp.json()
            except ValueError as exc:
                raise LLMProviderError(f"Ollama response is not valid JSON: {exc}") from exc
            msg = body.get("message") or {}
            content = msg.get("content")
            if not isinstance(content, str):
                raise LLMProviderError("Invalid Ollama response: message.content is not a string")
            cleaned = strip_think_blocks(content) if not self.think else content
            if not cleaned.strip():
                raise LLMProviderError("Empty completion content returned by Ollama")
            return cleaned
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Ollama request timed out ({self.model})") from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(f"Ollama transport error: {exc}") from exc

    async def aclose(self) -> None:
        await self._client.aclose()


class FailoverLLMProvider:
    """
    Отказоустойчивый каскад провайдеров с Circuit Breaker:
    - Закрытый SSH-туннель Ollama уходит в лёгкий cooldown (по умолчанию 30 с), перепроверяясь без рестарта.
    - HTTP 402 (исчерпан баланс OpenRouter) уходит в 300-секундный cooldown с автовозвратом после пополнения.
    - Перманентные коды (HTTP 401/403/404/410) выводят облачный провайдер из ротации.
    """

    PERMANENT_DISABLE_CODES = frozenset({401, 403, 404, 410})
    OLLAMA_404_COOLDOWN_SECONDS = 300.0
    BILLING_402_COOLDOWN_SECONDS = 300.0

    def __init__(
        self,
        providers: Sequence[LLMProvider],
        *,
        cooldown_seconds: float = 120.0,
        tunnel_cooldown_seconds: float = 30.0,
    ) -> None:
        if not providers:
            raise ValueError("FailoverLLMProvider requires at least one provider")
        self.providers = list(providers)
        self.cooldown_seconds = float(cooldown_seconds)
        self.tunnel_cooldown_seconds = float(tunnel_cooldown_seconds)
        self._disabled_until: dict[int, float] = {}
        self.last_used_provider: str = ""

    async def complete(
        self,
        messages: Sequence[MessageDict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 800,
        timeout: float | None = None,
        json_mode: bool = False,
    ) -> str:
        now = time.monotonic()
        last_err: Exception | None = None

        for idx, provider in enumerate(self.providers):
            blocked_until = self._disabled_until.get(idx, 0.0)
            if blocked_until > now:
                continue

            try:
                result = await provider.complete(
                    messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    json_mode=json_mode,
                )
                self.last_used_provider = repr(provider)
                return result
            except LLMHTTPError as exc:
                last_err = exc
                if exc.status_code == 404 and isinstance(provider, OllamaChatProvider):
                    self._disabled_until[idx] = now + self.OLLAMA_404_COOLDOWN_SECONDS
                    logger.warning(
                        "LLM provider #%d (%r) returned HTTP 404 — tripped for %.0fs",
                        idx + 1,
                        provider,
                        self.OLLAMA_404_COOLDOWN_SECONDS,
                    )
                elif exc.status_code == 402:
                    self._disabled_until[idx] = now + self.BILLING_402_COOLDOWN_SECONDS
                    logger.warning(
                        "LLM provider #%d (%r) returned HTTP 402 (credits) — tripped for %.0fs",
                        idx + 1,
                        provider,
                        self.BILLING_402_COOLDOWN_SECONDS,
                    )
                elif exc.status_code in self.PERMANENT_DISABLE_CODES:
                    self._disabled_until[idx] = float("inf")
                    logger.warning(
                        "LLM provider #%d (%r) returned HTTP %d — permanently tripped circuit breaker",
                        idx + 1,
                        provider,
                        exc.status_code,
                    )
                else:
                    self._disabled_until[idx] = now + self.cooldown_seconds
                    logger.warning(
                        "LLM provider #%d (%r) failed (%s) — tripped for %.0fs",
                        idx + 1,
                        provider,
                        exc,
                        self.cooldown_seconds,
                    )
            except LLMProviderError as exc:
                last_err = exc
                cd = self.tunnel_cooldown_seconds if isinstance(provider, OllamaChatProvider) else self.cooldown_seconds
                self._disabled_until[idx] = now + cd
                logger.info(
                    "LLM provider #%d (%r) unavailable (%s) — cooldown %.0fs",
                    idx + 1,
                    provider,
                    exc,
                    cd,
                )
            except (ValueError, json.JSONDecodeError) as exc:
                last_err = LLMProviderError(f"LLM response JSON parse error: {exc}")
                self._disabled_until[idx] = now + self.cooldown_seconds
                logger.warning(
                    "LLM provider #%d (%r) returned unparseable JSON — tripped for %.0fs",
                    idx + 1,
                    provider,
                    self.cooldown_seconds,
                )

        if last_err is not None:
            raise last_err
        raise LLMProviderError("All LLM providers in FailoverLLMProvider are currently circuit-broken")

    async def aclose(self) -> None:
        for provider in self.providers:
            await provider.aclose()


def build_cascade_llm_provider_from_env() -> FailoverLLMProvider:
    """Строит 3-уровневый каскад: RunPod Tunnel Ollama -> OpenRouter Qwen4 -> DeepSeek."""
    tiers: list[LLMProvider] = []

    tunnel_enabled = os.getenv("BRAIN_OLLAMA_TUNNEL_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")
    if tunnel_enabled:
        ollama_host = os.getenv("BRAIN_CORE_OLLAMA_HOST", "http://127.0.0.1:11434").strip()
        ollama_model = os.getenv("BRAIN_CORE_OLLAMA_MODEL", "qwen4-35b-a3b-q4ks").strip()
        tiers.append(
            OllamaChatProvider(
                model=ollama_model,
                host=ollama_host,
                think=False,
                total_timeout=float(os.getenv("BRAIN_OLLAMA_TIMEOUT", "25.0")),
                connect_timeout=float(os.getenv("BRAIN_OLLAMA_CONNECT_TIMEOUT", "0.8")),
            )
        )

    or_key = (os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
    if or_key:
        or_base = os.getenv("KRISTINA_OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
        or_model = os.getenv("KRISTINA_OPENROUTER_MODEL", "qwen/qwen4-35b-a3b").strip()
        disable_rsn = os.getenv("KRISTINA_QWEN_DISABLE_REASONING", "1").strip().lower() not in ("0", "false", "no")
        tiers.append(
            HTTPXChatCompletionsProvider(
                api_key=or_key,
                base_url=or_base,
                model=or_model,
                total_timeout=25.0,
                connect_timeout=4.0,
                disable_reasoning=disable_rsn,
            )
        )

    ds_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    if ds_key:
        ds_base = os.getenv("KRISTINA_DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").strip()
        ds_model = os.getenv("KRISTINA_DEEPSEEK_MODEL", "deepseek-chat").strip()
        tiers.append(
            HTTPXChatCompletionsProvider(
                api_key=ds_key,
                base_url=ds_base,
                model=ds_model,
                total_timeout=30.0,
                connect_timeout=5.0,
                disable_reasoning=False,
            )
        )

    if not tiers:
        raise ValueError("Neither OPENROUTER_API_KEY nor DEEPSEEK_API_KEY is configured for cascade")

    return FailoverLLMProvider(
        tiers,
        cooldown_seconds=float(os.getenv("KRISTINA_CASCADE_COOLDOWN_SEC", "120.0")),
        tunnel_cooldown_seconds=float(os.getenv("KRISTINA_TUNNEL_COOLDOWN_SEC", "30.0")),
    )
