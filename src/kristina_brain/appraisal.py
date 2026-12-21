"""
Модуль когнитивной предоценки входящих стимулов CognitiveAppraiser.
- Поддерживает канонические 5 реакций + словарь частых синонимов LLM (joy -> warmth и др.).
- Очищает <think>...</think> блоки гибридных моделей и логирует деградации провайдера.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .clock import ClockProvider, SystemClock
from .llm_provider import LLMProvider, LLMProviderError
from .profile import DEFAULT_PROFILE, PersonaProfile

logger = logging.getLogger(__name__)

ALLOWED_REACTIONS = frozenset({"curiosity", "warmth", "concern", "frustration", "neutral"})
ALLOWED_INTEREST_ACTIONS = frozenset({"keep", "open", "resolve", "ignore"})

REACTION_ALIASES: Mapping[str, str] = {
    "joy": "warmth",
    "happy": "warmth",
    "happiness": "warmth",
    "gratitude": "warmth",
    "affection": "warmth",
    "positive": "warmth",
    "interest": "curiosity",
    "interested": "curiosity",
    "curious": "curiosity",
    "intrigue": "curiosity",
    "worry": "concern",
    "worried": "concern",
    "anxiety": "concern",
    "anxious": "concern",
    "fear": "concern",
    "alarm": "concern",
    "anger": "frustration",
    "angry": "frustration",
    "annoyance": "frustration",
    "irritation": "frustration",
    "irritated": "frustration",
    "upset": "frustration",
    "calm": "neutral",
    "ack": "neutral",
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_REACTION_TOKEN = re.compile(r"[A-Za-z][A-Za-z_]{0,31}")


@dataclass(frozen=True, slots=True)
class ReactionEvidence:
    """Исходная метка и сила до замены, округления и подстановки значений."""

    raw: str | None
    intensity: float | None


@dataclass(frozen=True)
class Appraisal:
    reaction: str
    intensity: float
    source_quote: str
    interest_action: str
    topic: str
    reflection: str
    dialogue: dict[str, Any] | None = None
    detected_location: str | None = None
    detected_timezone: str | None = None
    environment_cue: str | None = None

    @classmethod
    def parse(cls, raw: str, user_input: str) -> Appraisal:
        """Строгий парсинг и нормализация JSON-ответа LLM с маппингом синонимов."""
        return cls._from_data(cls._decode(raw), user_input)

    @classmethod
    def parse_with_evidence(cls, raw: str, user_input: str) -> tuple[Appraisal, ReactionEvidence]:
        """Возвращает ту же оценку и два поля для теневого расчёта из одного ответа."""
        data = cls._decode(raw)
        label = data.get("reaction")
        token = label.strip() if isinstance(label, str) else ""
        strength = data.get("intensity")
        intensity = None
        if isinstance(strength, (float, int)) and not isinstance(strength, bool) and 0 <= strength <= 1:
            intensity = float(strength)
        evidence = ReactionEvidence(
            raw=token if _REACTION_TOKEN.fullmatch(token) else None,
            intensity=intensity,
        )
        return cls._from_data(data, user_input), evidence

    @staticmethod
    def _decode(raw: str) -> Mapping[str, Any]:
        cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
        fence_match = _JSON_FENCE_RE.search(cleaned)
        if fence_match:
            cleaned = fence_match.group(1)
        elif not cleaned.startswith("{"):
            brace_start = cleaned.find("{")
            brace_end = cleaned.rfind("}")
            if brace_start != -1 and brace_end > brace_start:
                cleaned = cleaned[brace_start : brace_end + 1]

        data = json.loads(cleaned)
        if not isinstance(data, Mapping):
            raise ValueError("Appraisal JSON must be an object")
        return data

    @classmethod
    def _from_data(cls, data: Mapping[str, Any], user_input: str) -> Appraisal:
        raw_reaction = str(data.get("reaction", "neutral")).strip().lower()
        reaction = REACTION_ALIASES.get(raw_reaction, raw_reaction)
        if reaction not in ALLOWED_REACTIONS:
            reaction = "neutral"

        raw_intensity = float(data.get("intensity", 0.4))
        intensity = max(0.0, min(1.0, round(raw_intensity, 4)))

        interest_action = str(data.get("interest_action", "keep")).strip().lower()
        if interest_action not in ALLOWED_INTEREST_ACTIONS:
            interest_action = "keep"

        quote = str(data.get("source_quote") or user_input[:120]).strip()
        topic = str(data.get("topic") or "general").strip()[:120]
        reflection = str(data.get("reflection") or "").strip()[:300]
        dialogue = data.get("dialogue")
        if dialogue is not None and not isinstance(dialogue, dict):
            dialogue = None

        def _opt_str(val: Any, max_len: int = 140) -> str | None:
            if val is None or not isinstance(val, str):
                return None
            cleaned_v = val.strip()
            if not cleaned_v or cleaned_v.lower() in ("null", "none", "unknown", "-"):
                return None
            return cleaned_v[:max_len]

        return cls(
            reaction=reaction,
            intensity=intensity,
            source_quote=quote,
            interest_action=interest_action,
            topic=topic,
            reflection=reflection,
            dialogue=dialogue,
            detected_location=_opt_str(data.get("detected_location"), 120),
            detected_timezone=_opt_str(data.get("detected_timezone"), 64),
            environment_cue=_opt_str(data.get("environment_cue"), 160),
        )


class CognitiveAppraiser:
    """Платформенно-независимый оценщик событий поверх протокола LLMProvider."""

    def __init__(
        self,
        llm: LLMProvider,
        *,
        profile: PersonaProfile = DEFAULT_PROFILE,
        clock: ClockProvider | None = None,
    ) -> None:
        self.llm = llm
        self.profile = profile
        self.clock: ClockProvider = clock or SystemClock(profile.timezone)

    def build_context_header(
        self,
        *,
        interest: Mapping[str, Any] | None = None,
        history: Sequence[Mapping[str, Any]] = (),
        profile: PersonaProfile | None = None,
    ) -> str:
        p = profile or self.profile
        if p.clock == "game":
            # Персонаж живёт по игровым часам: реальное время сервера ему не принадлежит.
            time_line = "Персонаж живёт в игровом мире, время суток задаёт игра."
        else:
            local_now = self.clock.now_local(p.timezone)
            time_line = f"Текущее локальное время ({p.locale_city_label}, {p.timezone}): {local_now.isoformat()}."
        parts = [
            f"{time_line} Оцени ТОЛЬКО последнее входящее сообщение пользователя "
            "(история дана лишь для контекста). Допустимые значения поля reaction СТРОГО из списка: "
            "curiosity, warmth, concern, frustration, neutral. "
            "Если в сообщении явно указана текущая страна/город собеседника или физическая обстановка вокруг него, "
            "заполни detected_location, detected_timezone (IANA, например Asia/Colombo) и environment_cue (иначе null).",
        ]
        if interest:
            parts.append(f"Текущий фокус интереса: {json.dumps(dict(interest), ensure_ascii=False)}")
        if history:
            trimmed = [
                {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))[:300]} for m in history[-6:]
            ]
            parts.append(f"Краткая история диалога: {json.dumps(trimmed, ensure_ascii=False)}")
        return "\n".join(parts)

    async def assess_event(
        self,
        user_input: str,
        *,
        history: Sequence[Mapping[str, Any]] = (),
        interest: Mapping[str, Any] | None = None,
        dialogue: Mapping[str, Any] | None = None,
        profile: PersonaProfile | None = None,
    ) -> Appraisal | None:
        if not user_input or not user_input.strip():
            return None
        p = profile or self.profile

        user_block = (
            f"{self.build_context_header(interest=interest, history=history, profile=p)}\n"
            f"Входящее сообщение пользователя: {json.dumps(user_input, ensure_ascii=False)}"
        )
        messages = [
            {"role": "system", "content": p.appraisal_system_prompt},
            {"role": "user", "content": user_block},
        ]

        try:
            raw = await self.llm.complete(
                messages,
                temperature=0.2,
                max_tokens=900 if dialogue is not None else 450,
                timeout=25.0,
                json_mode=True,
            )
            return Appraisal.parse(raw, user_input)
        except LLMProviderError as exc:
            logger.warning("CognitiveAppraiser LLM error: %s", exc)
            return None
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning("CognitiveAppraiser JSON parse error: %s", exc)
            return None
