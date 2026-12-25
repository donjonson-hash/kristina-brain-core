"""
Декларативные профили персоны и матрица Big Five (закрытие AUD-06 + база под B2D SDK).
Позволяет конфигурировать любого агента (Кристина, языковой тьютор, игровой NPC, B2B CSM)
через JSON/словарь без редактирования Python-кода.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class BigFiveTraits:
    extraversion: float = 0.7
    neuroticism: float = 0.4
    openness: float = 0.8
    agreeableness: float = 0.6
    conscientiousness: float = 0.5

    def __post_init__(self) -> None:
        for attr in ("extraversion", "neuroticism", "openness", "agreeableness", "conscientiousness"):
            val = getattr(self, attr)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"BigFive trait '{attr}' must be in [0.0, 1.0], got {val}")

    def to_dict(self) -> dict[str, float]:
        return {
            "extraversion": self.extraversion,
            "neuroticism": self.neuroticism,
            "openness": self.openness,
            "agreeableness": self.agreeableness,
            "conscientiousness": self.conscientiousness,
        }


@dataclass(frozen=True)
class ModeSpec:
    baseline: float
    half_life_hours: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.baseline <= 1.0):
            raise ValueError(f"baseline must be in [0.0, 1.0], got {self.baseline}")
        if self.half_life_hours <= 0.0:
            raise ValueError(f"half_life_hours must be > 0, got {self.half_life_hours}")


# Языки строк состояния для LLM.
LANGUAGES: tuple[str, ...] = ("en", "ru")


@dataclass(frozen=True)
class PersonaProfile:
    """Переносимая конфигурация агента для мультитенантного рантайма."""

    persona_id: str
    display_name: str
    timezone: str = "UTC"
    locale_city_label: str = "UTC"
    night_hours: tuple[int, int] = (23, 7)  # (start_hour, end_hour) в локальной таймзоне агента
    counterparty_night_hours: tuple[int, int] = (23, 8)  # не будить собеседника в его поясе
    pacing_min_delay_seconds: float = 12.0
    pacing_max_delay_seconds: float = 75.0
    traits: BigFiveTraits = field(default_factory=BigFiveTraits)
    proactive_threshold: float = 0.62
    proactive_cooldown_seconds: int = 7200
    enable_slow_modes_in_decisions: bool = False  # Флаг активации влияния 12 медленных мод (вместо только shadow)
    # Замкнутая петля самообучения (learning.py): награда из исходов проактивных
    # сообщений, автоматический сон в тихие часы, влияние выученных синапсов на решение.
    adaptive_learning: bool = False
    learning_reply_window_hours: float = 12.0
    learning_auto_sleep_interval_hours: float = 20.0
    learning_max_outreach_shift: float = 0.15
    # Моторные гейты нервной сети в решении (v1.9.0): срабатывание gate_urgent_escalation
    # держит проактивность, gate_creative_imagination поднимает желание поделиться.
    neural_gates_in_decisions: bool = False
    urgent_gate_hold_hours: float = 6.0
    creative_gate_window_hours: float = 12.0
    creative_gate_share_boost: float = 0.12
    # Гомеостаз в решении (v1.9.0): истощённый агент (оцепенение, «биоробот») и агент
    # под ГАМК-тормозом не пишет первым.
    homeostasis_in_decisions: bool = False
    gaba_outreach_brake: float = 0.55
    # Лестница регулятора поведения (MATHSPEC §11, ADR-0008 шаг 2): только агенты/NPC.
    # Флаг тенанта; оси дрейфа задаёт клиент (фиксированный упорядоченный набор).
    governor_in_decisions: bool = False
    governor_axes: tuple[str, ...] = ()
    appraisal_system_prompt: str = (
        "You are an objective cognitive appraisal classifier for an autonomous agent. "
        "Evaluate the incoming user message and return strict JSON."
    )
    persona_system_prompt: str = "You are a helpful, context-aware autonomous agent."
    custom_modes: Mapping[str, ModeSpec] = field(default_factory=dict)
    # Часы персонажа (ADR-0003): "wall" — реальное время в timezone; "game" — игровой час,
    # который сообщает игра (game_hour). game_day_minutes — длина игровых суток в реальных
    # минутах: между сообщениями час идёт сам; 0 — час стоит до следующего game_hour.
    clock: str = "wall"
    game_day_minutes: float = 0.0
    # Язык строк состояния для LLM (for_llm, mood_description, контекст мира собеседника):
    # "en" по умолчанию; "ru" — для русскоязычных продуктов (Кристина).
    language: str = "en"
    # Automatic attention on input and heartbeat. Direct queries remain available to all hosts.
    memory_neurons: bool = False
    # Use the current confirmed location of this relationship for the agent's wall clock.
    scene_clock: bool = False
    # Classify registered sources and enable attention on input and heartbeat.
    memory_routing: bool = False
    # Explain search and select a private reflection task. Does not authorize outreach.
    memory_coordinator: bool = False
    memory_reappraisal: bool = False
    memory_reflection: bool = False
    memory_revisit: bool = False
    memory_desire: bool = False
    memory_priority: bool = False
    memory_criteria: bool = False
    memory_pause: bool = False
    memory_timing: bool = False
    memory_habit: bool = False
    memory_preference: bool = False
    memory_values: bool = False

    def __post_init__(self) -> None:
        if type(self.memory_values) is not bool or (self.memory_values and not self.memory_preference):
            raise ValueError("memory_values requires a boolean and enabled memory_preference")
        if type(self.memory_preference) is not bool or (self.memory_preference and not self.memory_habit):
            raise ValueError("memory_preference requires a boolean and enabled memory_habit")
        if type(self.memory_habit) is not bool or (self.memory_habit and not self.memory_timing):
            raise ValueError("memory_habit requires a boolean and enabled memory_timing")
        if type(self.memory_timing) is not bool or (self.memory_timing and not self.memory_pause):
            raise ValueError("memory_timing requires a boolean and enabled memory_pause")
        if type(self.memory_pause) is not bool or (self.memory_pause and not self.memory_criteria):
            raise ValueError("memory_pause requires a boolean and enabled memory_criteria")
        if type(self.memory_criteria) is not bool or (self.memory_criteria and not self.memory_priority):
            raise ValueError("memory_criteria requires a boolean and enabled memory_priority")
        if type(self.memory_priority) is not bool or (self.memory_priority and not self.memory_desire):
            raise ValueError("memory_priority requires a boolean and enabled memory_desire")
        if type(self.memory_desire) is not bool or (self.memory_desire and not self.memory_revisit):
            raise ValueError("memory_desire requires a boolean and enabled memory_revisit")
        if type(self.memory_revisit) is not bool or (self.memory_revisit and not self.memory_reflection):
            raise ValueError("memory_revisit requires a boolean and enabled memory_reflection")
        if type(self.memory_reflection) is not bool:
            raise ValueError("memory_reflection must be a boolean")
        if self.memory_reflection and not self.memory_reappraisal:
            raise ValueError("memory_reflection requires memory_reappraisal")
        if type(self.memory_reappraisal) is not bool:
            raise ValueError("memory_reappraisal must be a boolean")
        if self.memory_reappraisal and not (self.memory_routing and self.memory_coordinator):
            raise ValueError("memory_reappraisal requires memory_routing and memory_coordinator")
        if type(self.memory_coordinator) is not bool:
            raise ValueError("memory_coordinator must be a boolean")
        if type(self.memory_neurons) is not bool:
            raise ValueError("memory_neurons must be a boolean")
        if type(self.scene_clock) is not bool:
            raise ValueError("scene_clock must be a boolean")
        if type(self.memory_routing) is not bool:
            raise ValueError("memory_routing must be a boolean")
        ZoneInfo(self.timezone)
        start_h, end_h = self.night_hours
        if not (0 <= start_h <= 23 and 0 <= end_h <= 23):
            raise ValueError(f"Invalid night_hours={self.night_hours}")
        if not (0.0 < self.proactive_threshold <= 1.0):
            raise ValueError(f"Invalid proactive_threshold={self.proactive_threshold}")
        if self.proactive_cooldown_seconds < 0:
            raise ValueError("proactive_cooldown_seconds must be >= 0")
        if not (0.5 <= self.learning_reply_window_hours <= 168.0):
            raise ValueError("learning_reply_window_hours must be within [0.5, 168]")
        if not (1.0 <= self.learning_auto_sleep_interval_hours <= 168.0):
            raise ValueError("learning_auto_sleep_interval_hours must be within [1, 168]")
        if not (0.0 <= self.learning_max_outreach_shift <= 0.5):
            raise ValueError("learning_max_outreach_shift must be within [0, 0.5]")
        if not (0.0 <= self.urgent_gate_hold_hours <= 72.0):
            raise ValueError("urgent_gate_hold_hours must be within [0, 72]")
        if not (0.25 <= self.creative_gate_window_hours <= 72.0):
            raise ValueError("creative_gate_window_hours must be within [0.25, 72]")
        if not (0.0 <= self.creative_gate_share_boost <= 0.5):
            raise ValueError("creative_gate_share_boost must be within [0, 0.5]")
        if not (0.2 <= self.gaba_outreach_brake <= 1.0):
            raise ValueError("gaba_outreach_brake must be within [0.2, 1]")
        if any(not ax or not isinstance(ax, str) for ax in self.governor_axes):
            raise ValueError("governor_axes must be non-empty strings")
        if len(set(self.governor_axes)) != len(self.governor_axes):
            raise ValueError("governor_axes must be unique")
        if self.governor_in_decisions and not self.governor_axes:
            raise ValueError("governor_in_decisions requires non-empty governor_axes")
        if self.clock not in ("wall", "game"):
            raise ValueError(f"clock must be 'wall' or 'game', got {self.clock!r}")
        if not (0.0 <= self.game_day_minutes <= 10080.0):
            raise ValueError("game_day_minutes must be within [0, 10080]")
        if self.language not in LANGUAGES:
            raise ValueError(f"language must be one of {LANGUAGES}, got {self.language!r}")

    def is_night_at(self, local_hour: int) -> bool:
        start_h, end_h = self.night_hours
        if start_h <= end_h:
            return start_h <= local_hour < end_h
        return local_hour >= start_h or local_hour < end_h

    @classmethod
    def from_json_file(cls, path: str | Path) -> PersonaProfile:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PersonaProfile:
        traits_raw = data.get("traits") or {}
        traits = BigFiveTraits(**traits_raw) if isinstance(traits_raw, Mapping) else BigFiveTraits()
        modes_raw = data.get("custom_modes") or {}
        modes: dict[str, ModeSpec] = {}
        if isinstance(modes_raw, Mapping):
            for k, v in modes_raw.items():
                if isinstance(v, Mapping):
                    modes[str(k)] = ModeSpec(
                        baseline=float(v["baseline"]),
                        half_life_hours=float(v["half_life_hours"]),
                    )
        nh = data.get("night_hours", [23, 7])
        night_tuple = (int(nh[0]), int(nh[1])) if isinstance(nh, (list, tuple)) and len(nh) == 2 else (23, 7)
        return cls(
            persona_id=str(data["persona_id"]),
            display_name=str(data.get("display_name", data["persona_id"])),
            timezone=str(data.get("timezone", "UTC")),
            locale_city_label=str(data.get("locale_city_label", data.get("timezone", "UTC"))),
            night_hours=night_tuple,
            counterparty_night_hours=(
                int(data.get("counterparty_night_hours", [23, 8])[0]),
                int(data.get("counterparty_night_hours", [23, 8])[1]),
            ),
            pacing_min_delay_seconds=float(data.get("pacing_min_delay_seconds", 12.0)),
            pacing_max_delay_seconds=float(data.get("pacing_max_delay_seconds", 75.0)),
            traits=traits,
            proactive_threshold=float(data.get("proactive_threshold", 0.62)),
            proactive_cooldown_seconds=int(data.get("proactive_cooldown_seconds", 7200)),
            enable_slow_modes_in_decisions=bool(data.get("enable_slow_modes_in_decisions", False)),
            adaptive_learning=bool(data.get("adaptive_learning", False)),
            learning_reply_window_hours=float(data.get("learning_reply_window_hours", 12.0)),
            learning_auto_sleep_interval_hours=float(data.get("learning_auto_sleep_interval_hours", 20.0)),
            learning_max_outreach_shift=float(data.get("learning_max_outreach_shift", 0.15)),
            neural_gates_in_decisions=bool(data.get("neural_gates_in_decisions", False)),
            urgent_gate_hold_hours=float(data.get("urgent_gate_hold_hours", 6.0)),
            creative_gate_window_hours=float(data.get("creative_gate_window_hours", 12.0)),
            creative_gate_share_boost=float(data.get("creative_gate_share_boost", 0.12)),
            homeostasis_in_decisions=bool(data.get("homeostasis_in_decisions", False)),
            gaba_outreach_brake=float(data.get("gaba_outreach_brake", 0.55)),
            governor_in_decisions=bool(data.get("governor_in_decisions", False)),
            governor_axes=tuple(str(a) for a in data.get("governor_axes", ())),
            appraisal_system_prompt=str(
                data.get(
                    "appraisal_system_prompt",
                    "Оцени входящее сообщение пользователя и верни строго валидный JSON по схеме Appraisal.",
                )
            ),
            persona_system_prompt=str(data.get("persona_system_prompt", "")),
            custom_modes=modes,
            clock=str(data.get("clock", "wall")),
            game_day_minutes=float(data.get("game_day_minutes", 0.0)),
            language=str(data.get("language", "en")),
            memory_neurons=data.get("memory_neurons", False),
            scene_clock=data.get("scene_clock", False),
            memory_desire=data.get("memory_desire", False),
            memory_priority=data.get("memory_priority", False),
            memory_criteria=data.get("memory_criteria", False),
            memory_pause=data.get("memory_pause", False),
            memory_timing=data.get("memory_timing", False),
            memory_habit=data.get("memory_habit", False),
            memory_preference=data.get("memory_preference", False),
            memory_values=data.get("memory_values", False),
            memory_revisit=data.get("memory_revisit", False),
            memory_reflection=data.get("memory_reflection", False),
            memory_reappraisal=data.get("memory_reappraisal", False),
            memory_coordinator=data.get("memory_coordinator", False),
            memory_routing=data.get("memory_routing", False),
        )


# Нейтральный профиль ядра (ADR-0003): у ядра нет встроенной персоны. Продукт задаёт
# характер сам — своим PersonaProfile, паком (packs.py) или листом персонажа.
DEFAULT_PROFILE = PersonaProfile(
    persona_id="default",
    display_name="Agent",
    traits=BigFiveTraits(
        extraversion=0.5,
        neuroticism=0.5,
        openness=0.5,
        agreeableness=0.5,
        conscientiousness=0.5,
    ),
)
