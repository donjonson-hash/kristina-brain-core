"""
Неблокирующее быстрое эмоциональное ядро AsyncEmotionalCore.
- Сохраняет доменную физику 7 параметров состояния (energy, happiness, curiosity, anxiety,
  loneliness, creativity, irritation), Big Five и криптографическую идемпотентность SHA-256.
- Полностью отвязано от синхронного sqlite3, threading.RLock и хардкода Europe/Stockholm.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from ._locks import TaskLock
from .clock import ClockProvider, SystemClock
from .profile import DEFAULT_PROFILE, PersonaProfile
from .state_store import StateStore

FAST_STATE_KEYS = (
    "energy",
    "happiness",
    "curiosity",
    "anxiety",
    "loneliness",
    "creativity",
    "irritation",
)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, round(float(value), 4)))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EmotionalEvent:
    """Идемпотентный ключ события сообщения (совместим с emotional_core.EmotionalEvent)."""

    session_sha256: str
    event_id: str
    input_sha256: str

    @classmethod
    def from_message(cls, session_id: str, event_id: str, user_input: str) -> EmotionalEvent:
        if not str(session_id).strip() or not str(event_id).strip():
            raise ValueError("session_id and event_id must be non-empty")
        return cls(
            session_sha256=_sha256_text(str(session_id)),
            event_id=str(event_id),
            input_sha256=_sha256_text(str(user_input)),
        )


REACTION_DELTAS: Mapping[str, Mapping[str, float]] = {
    "curiosity": {"curiosity": 0.16, "energy": 0.05, "loneliness": -0.08, "creativity": 0.07},
    "warmth": {"happiness": 0.15, "loneliness": -0.14, "anxiety": -0.08, "irritation": -0.08},
    "concern": {"anxiety": 0.12, "curiosity": 0.04, "happiness": -0.05, "loneliness": -0.04},
    "frustration": {"irritation": 0.18, "anxiety": 0.08, "happiness": -0.10, "energy": -0.05},
    "neutral": {"loneliness": -0.04, "curiosity": 0.02},
}


_MOOD_TEXT: Mapping[str, Mapping[str, str]] = {
    "en": {
        "sleepy": "sleepy, calm night mood",
        "irritated": "tense and irritated",
        "warm": "warm, energetic and engaged",
        "curious": "lively, curious interest",
        "lonely": "missing company, wants to reach out",
        "steady": "steady, natural working state",
    },
    "ru": {
        "sleepy": "сонная, спокойная ночная атмосфера",
        "irritated": "напряжённая, раздражённая",
        "warm": "тёплая, энергичная и вовлечённая",
        "curious": "живой исследовательский интерес",
        "lonely": "нехватка общения, желание написать",
        "steady": "ровное, естественное рабочее состояние",
    },
}


def validate_game_hour(hour: float) -> float:
    """Игровой час: число в [0, 24)."""
    value = float(hour)
    if math.isnan(value) or not (0.0 <= value < 24.0):
        raise ValueError(f"game_hour must be within [0, 24), got {hour}")
    return value


class AsyncEmotionalCore:
    """Асинхронное быстрое эмоциональное ядро для любого scope_id и профиля персоны."""

    def __init__(
        self,
        store: StateStore,
        *,
        profile: PersonaProfile = DEFAULT_PROFILE,
        clock: ClockProvider | None = None,
    ) -> None:
        self.store = store
        self.profile = profile
        self._scope_locks: dict[str, TaskLock] = {}
        self.clock: ClockProvider = clock or SystemClock(profile.timezone)

    def _default_baseline_state(self, profile: PersonaProfile | None = None) -> dict[str, float]:
        return self.baseline_for(profile or self.profile)

    @staticmethod
    def baseline_for(profile: PersonaProfile) -> dict[str, float]:
        """Read the profile baseline without opening a state store."""
        t = profile.traits
        return {
            "energy": _clamp01(0.55 + 0.15 * t.extraversion),
            "happiness": _clamp01(0.50 + 0.12 * t.agreeableness - 0.08 * t.neuroticism),
            "curiosity": _clamp01(0.48 + 0.22 * t.openness),
            "anxiety": _clamp01(0.18 + 0.25 * t.neuroticism),
            "loneliness": _clamp01(0.22 + 0.15 * t.extraversion),
            "creativity": _clamp01(0.45 + 0.25 * t.openness),
            "irritation": _clamp01(0.10 + 0.12 * t.neuroticism - 0.06 * t.agreeableness),
        }

    async def get_emotional_state(
        self, scope_id: str = "default", *, profile: PersonaProfile | None = None
    ) -> dict[str, Any]:
        """Состояние scope; ``profile`` — характер этого scope (иначе профиль ядра)."""
        p = profile or self.profile
        stored = await self.store.load_fast_state(scope_id)
        local_now = self.clock.now_local(p.timezone)
        return self._state_view(scope_id, stored, p, local_now, self.clock.now_utc())

    def _state_view(
        self, scope_id: str, stored: Mapping[str, Any] | None, p: PersonaProfile,
        local_now: datetime, utc_now: datetime,
    ) -> dict[str, Any]:
        game_clock = stored.get("game_clock") if stored else None
        local_hour = self._local_hour(p, local_now, utc_now, game_clock)
        is_night = local_hour is not None and p.is_night_at(int(local_hour) % 24)

        if stored and "state" in stored:
            vec = {k: _clamp01(stored["state"].get(k, 0.5)) for k in FAST_STATE_KEYS}
            updated_at = stored.get("updated_at", utc_now.isoformat())
            recent = list(stored.get("recent_experiences", []))[-10:]
        else:
            vec = self._default_baseline_state(p)
            updated_at = utc_now.isoformat()
            recent = []

        dominant_emotion = max(vec, key=lambda k: vec[k])
        dominant_value = vec[dominant_emotion]

        return {
            "scope_id": scope_id,
            "state": vec,
            "traits": p.traits.to_dict(),
            "dominant_emotion": dominant_emotion,
            "dominant_value": dominant_value,
            "mood_description": self._describe_mood(vec, is_night=is_night, language=p.language),
            "for_llm": self._format_for_llm(
                vec, is_night=is_night, local_now=local_now, profile=p, local_hour=local_hour
            ),
            "updated_at": updated_at,
            "is_night": is_night,
            "clock": p.clock,
            "local_hour": local_hour,
            "game_clock": game_clock,
            "timezone": p.timezone,
            "local_now": local_now.isoformat() if p.clock == "wall" else None,
            "recent_experiences": recent,
        }

    @staticmethod
    def _local_hour(
        p: PersonaProfile, local_now: datetime, utc_now: datetime, game_clock: Mapping[str, Any] | None
    ) -> float | None:
        """Час суток персонажа: реальный в его timezone или игровой (None — игра час не сообщала)."""
        if p.clock != "game":
            return local_now.hour
        if not game_clock:
            return None
        hour = float(game_clock["hour"])
        if p.game_day_minutes > 0:
            reported = datetime.fromisoformat(str(game_clock["at"]))
            elapsed_min = max(0.0, (utc_now - reported).total_seconds() / 60.0)
            hour += elapsed_min * 24.0 / p.game_day_minutes
        return round(hour % 24.0, 4)

    async def set_game_hour(self, scope_id: str, hour: float, *, profile: PersonaProfile | None = None) -> None:
        """Запоминает игровой час scope (для clock="game"); эмоции и их время не трогает."""
        hour = validate_game_hour(hour)
        async with self._lock_for(scope_id):
            current = await self.get_emotional_state(scope_id, profile=profile)
            await self.store.save_fast_state_atomic(
                scope_id,
                {
                    "state": current["state"],
                    "updated_at": current["updated_at"],
                    "recent_experiences": current["recent_experiences"],
                    "game_clock": {"hour": hour, "at": self.clock.now_utc().isoformat()},
                },
            )

    def _lock_for(self, scope_id: str) -> TaskLock:
        """Serialize fast-state changes across tasks, including shared affect.

        Ingest may already hold this lock when it calls evolve() or set_game_hour().
        """
        lock = self._scope_locks.get(scope_id)
        if lock is None:
            lock = TaskLock()
            self._scope_locks[scope_id] = lock
        return lock

    def project_state(
        self,
        scope_id: str,
        raw: Mapping[str, Any] | None,
        *,
        at: datetime,
        profile: PersonaProfile,
        hours_since_contact: float,
    ) -> dict[str, Any]:
        """Project one quiet interval from a frozen snapshot, without applying an event."""
        now = at.astimezone(UTC)
        local = now.astimezone(ZoneInfo(profile.timezone))
        current = self._state_view(scope_id, raw, profile, local, now)
        projected = {
            "state": self._drift(current, profile, now, {"hours_since_contact": hours_since_contact}),
            "updated_at": now.isoformat(),
            "recent_experiences": deepcopy(current["recent_experiences"]),
            "game_clock": deepcopy(current["game_clock"]),
        }
        return self._state_view(scope_id, projected, profile, local, now)

    def _drift(
        self, current: Mapping[str, Any], p: PersonaProfile, utc_now: datetime,
        context: Mapping[str, Any] | None,
    ) -> dict[str, float]:
        vec = dict(current["state"])
        baseline = self._default_baseline_state(p)
        is_night = bool(current["is_night"])

        prev_dt = datetime.fromisoformat(str(current["updated_at"]))
        if prev_dt.tzinfo is None:
            prev_dt = prev_dt.replace(tzinfo=UTC)
        elapsed_hours = max(0.0, (utc_now - prev_dt.astimezone(UTC)).total_seconds() / 3600.0)

        # 1. Мягкая релаксация к личностному baseline (скорость ~12% в час)
        relax_factor = min(0.65, elapsed_hours * 0.12)
        if relax_factor > 0:
            for k in FAST_STATE_KEYS:
                vec[k] = _clamp01(vec[k] + (baseline[k] - vec[k]) * relax_factor)

        # 2. Естественная динамика паузы контакта и циркадного ритма.
        #    Сдвиги считаются по прошедшему времени, а не за вызов: итог не должен
        #    зависеть от того, как часто клиент вызывает heartbeat.
        #    ОСОЗНАННОЕ ИСКЛЮЧЕНИЕ: ночной дрейф ниже ограничен одним часом на вызов
        #    (см. комментарий там же) — для гэпов больше часа итог зависит от частоты.
        hours_since_contact = float((context or {}).get("hours_since_contact", elapsed_hours))
        extraversion = p.traits.extraversion

        def _silence_loneliness(gap_hours: float) -> float:
            return min(0.25, max(0.0, gap_hours - 2.0) * 0.02 * extraversion)

        # Только прирост за интервал с прошлого обновления: f(gap) - f(gap - elapsed).
        loneliness_drift = _silence_loneliness(hours_since_contact) - _silence_loneliness(
            hours_since_contact - elapsed_hours
        )
        if loneliness_drift > 0.0:
            vec["loneliness"] = _clamp01(vec["loneliness"] + loneliness_drift)

        # Ночной дрейг: СКОРОСТЬ ЗА ЧАС НОЧИ, но не больше ОДНОГО часа на вызов.
        # Это осознанное ограничение, а не упущение (батарейку за простой не сливаем):
        # дрейг моделирует АКТИВНЫЕ ночные часы, а долгий простой должен уходить в
        # релаксацию к baseline и сон, а не высаживать быструю аффективную систему
        # (замер: один вызов после 52ч простоя начислял бы 16ч ночи = -0.96 энергии,
        # и сценарий «оживление после конфликта» переставал работать).
        # Следствие: при гэпах > 1ч ночной дрейг НЕДОСЧИТЫВАЕТСЯ (частото-зависимость
        # принята осознанно); при вызовах чаще часа итог телескопируется точно.
        night_hours = min(1.0, elapsed_hours)
        if is_night:
            vec["energy"] = _clamp01(vec["energy"] - 0.06 * night_hours)
            vec["creativity"] = _clamp01(vec["creativity"] + 0.03 * night_hours)

        return vec

    async def evolve(
        self,
        scope_id: str = "default",
        context: Mapping[str, Any] | None = None,
        *,
        reaction: str | None = None,
        intensity: float = 0.5,
        reflection: str | None = None,
        event: EmotionalEvent | None = None,
        profile: PersonaProfile | None = None,
    ) -> dict[str, Any]:
        async with self._lock_for(scope_id):
            return await self._evolve_unlocked(
                scope_id, context, reaction=reaction, intensity=intensity, reflection=reflection, event=event,
                profile=profile,
            )

    async def _evolve_unlocked(
        self,
        scope_id: str = "default",
        context: Mapping[str, Any] | None = None,
        *,
        reaction: str | None = None,
        intensity: float = 0.5,
        reflection: str | None = None,
        event: EmotionalEvent | None = None,
        profile: PersonaProfile | None = None,
    ) -> dict[str, Any]:
        """
        Эволюционирует 7 быстрых параметров с учётом:
        1) времени с прошлого обновления (гомеостатический возврат к baseline + рост loneliness при молчании),
        2) циркадного окна ночи из PersonaProfile,
        3) когнитивной оценки входящего стимула (reaction + intensity),
        4) атомарной дедупликации по EmotionalEvent.
        """
        p = profile or self.profile
        current = await self.get_emotional_state(scope_id, profile=p)
        utc_now = self.clock.now_utc()
        vec = self._drift(current, p, utc_now, context)

        # 3. Применение входящей когнитивной реакции
        recent = list(current.get("recent_experiences", []))
        if reaction:
            norm_reaction = reaction if reaction in REACTION_DELTAS else "neutral"
            scaled = max(0.05, min(1.0, float(intensity)))
            for param, delta in REACTION_DELTAS[norm_reaction].items():
                vec[param] = _clamp01(vec[param] + delta * scaled)
            if reflection:
                recent.append(
                    {
                        "at": utc_now.isoformat(),
                        "reaction": norm_reaction,
                        "intensity": round(scaled, 3),
                        "reflection": str(reflection)[:200],
                    }
                )
                recent = recent[-10:]

        payload: dict[str, Any] = {
            "state": vec,
            "updated_at": utc_now.isoformat(),
            "recent_experiences": recent,
        }
        if current.get("game_clock"):
            payload["game_clock"] = current["game_clock"]
        event_tuple = (
            (event.session_sha256, event.event_id, event.input_sha256, utc_now.isoformat())
            if event is not None
            else None
        )

        applied = await self.store.save_fast_state_atomic(
            scope_id,
            payload,
            event_tuple=event_tuple,
        )
        result = await self.get_emotional_state(scope_id, profile=p)
        result["event_applied"] = applied
        return result

    async def record_experiment(
        self, experiment_id: str, outcome: str, *, scope_id: str = "default", profile: PersonaProfile | None = None
    ) -> bool:
        utc_now = self.clock.now_utc().isoformat()
        inserted = await self.store.record_experiment_once(scope_id, experiment_id, outcome, utc_now)
        if inserted:
            delta_reaction = "curiosity" if outcome == "success" else "concern"
            await self.evolve(scope_id, reaction=delta_reaction, intensity=0.35, profile=profile)
        return inserted

    @staticmethod
    def _describe_mood(vec: Mapping[str, float], *, is_night: bool, language: str = "en") -> str:
        if is_night and vec["energy"] < 0.4:
            key = "sleepy"
        elif vec["irritation"] > 0.6:
            key = "irritated"
        elif vec["happiness"] > 0.68 and vec["energy"] > 0.6:
            key = "warm"
        elif vec["curiosity"] > 0.65:
            key = "curious"
        elif vec["loneliness"] > 0.6:
            key = "lonely"
        else:
            key = "steady"
        return _MOOD_TEXT[language][key]

    def _format_for_llm(
        self,
        vec: Mapping[str, float],
        *,
        is_night: bool,
        local_now: datetime,
        profile: PersonaProfile | None = None,
        local_hour: float | None = None,
    ) -> str:
        p = profile or self.profile
        if p.clock == "game":
            # Игровые персонажи: время из игры, а не серверное, и по-английски —
            # пак game_npc и SDK для студий англоязычные.
            if local_hour is None:
                when = "not reported yet (treated as day)"
            else:
                minutes = int(round(local_hour * 60)) % (24 * 60)
                when = f"{minutes // 60:02d}:{minutes % 60:02d} ({'night' if is_night else 'day'})"
            return (
                f"Game time: {when}. "
                f"Mood: energy={vec['energy']:.2f}, happiness={vec['happiness']:.2f}, "
                f"curiosity={vec['curiosity']:.2f}, anxiety={vec['anxiety']:.2f}, "
                f"loneliness={vec['loneliness']:.2f}, creativity={vec['creativity']:.2f}, "
                f"irritation={vec['irritation']:.2f}."
            )
        if p.language == "en":
            return (
                f"Local time ({p.locale_city_label}): {local_now.strftime('%Y-%m-%d %H:%M')} "
                f"({'night' if is_night else 'day'}). "
                f"Mood: energy={vec['energy']:.2f}, happiness={vec['happiness']:.2f}, "
                f"curiosity={vec['curiosity']:.2f}, anxiety={vec['anxiety']:.2f}, "
                f"loneliness={vec['loneliness']:.2f}, creativity={vec['creativity']:.2f}, "
                f"irritation={vec['irritation']:.2f}."
            )
        return (
            f"Локальное время ({p.locale_city_label}): {local_now.strftime('%Y-%m-%d %H:%M')} "
            f"({'ночь' if is_night else 'день'}). "
            f"Состояние: energy={vec['energy']:.2f}, happiness={vec['happiness']:.2f}, "
            f"curiosity={vec['curiosity']:.2f}, anxiety={vec['anxiety']:.2f}, "
            f"loneliness={vec['loneliness']:.2f}, creativity={vec['creativity']:.2f}, "
            f"irritation={vec['irritation']:.2f}."
        )
