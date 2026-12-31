"""Ценность дела и связь «потребность → закрывающие действия» из опыта ядра.

Опора на ядро, без выдумывания API:
- `autonomous/valuation.py::_balance` — ценность как «облегчение минус затрата», где обе
  величины измеряются до и после действия. Комментарий ядра: «Neither term depends on the
  object label.» Берётся сама формула.
- `emotions.FAST_STATE_KEYS` — состояние ядра, к которому формула применяется.
- семантика `retry.discounted` — дисконтирование ценности по времени и числу попыток.

Объявленные правила разработчика (названы заранее, как LINK_WEIGHT в Lack-First):
- какие ключи состояния считаются облегчением, а какие затратой;
- ценность дела есть среднее измеренных эффектов попыток.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .emotions import FAST_STATE_KEYS

VERSION = "experienced-value.v1"

# Объявлено в предрегистрации §2, до прогона.
RELIEF_UP = ("happiness",)            # рост — облегчение
RELIEF_DOWN = ("irritation", "anxiety")  # снижение — облегчение
COST_DOWN = ("energy",)               # падение — затрата


def measure_effect(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Эффект попытки по формуле ядра _balance, применённой к FAST_STATE_KEYS."""
    def g(state: Mapping[str, Any], key: str) -> float:
        return float(state.get(key, 0.5))

    relief = 0.0
    for k in RELIEF_UP:
        relief += g(after, k) ** 2 - g(before, k) ** 2
    for k in RELIEF_DOWN:
        relief += g(before, k) ** 2 - g(after, k) ** 2
    cost = 0.0
    for k in COST_DOWN:
        cost += (1 - g(after, k)) ** 2 - (1 - g(before, k)) ** 2
    return {
        "relief": round(relief, 8),
        "cost": round(cost, 8),
        "value": round(relief - cost, 8),
        "formula": "relief - cost (autonomous/valuation.py::_balance)",
    }


def average_value(effects: Sequence[Mapping[str, Any]]) -> float:
    """Ценность дела как среднее измеренных эффектов попыток."""
    if not effects:
        return 0.0
    return round(sum(float(e["value"]) for e in effects) / len(effects), 8)


def learned_closing_actions(history: Sequence[Mapping[str, Any]]) -> list[str]:
    """N, выведенное из истории исходов: только действия, закрывавшие потребность.

    history — записи вида {"action": str, "closed_need": bool}.
    При пустой истории N пусто, а не задано разработчиком.
    """
    out: list[str] = []
    for row in history:
        action = row.get("action")
        if row.get("closed_need") and action and action not in out:
            out.append(action)
    return out


class ExperiencedMatter:
    """Дело, ценность которого возникает из измеренного эффекта собственных попыток."""

    def __init__(self, *, subject: str, fast_state: Mapping[str, Any],
                 assigned_gain: float | None = None) -> None:
        self.subject = subject
        self.fast_state = {k: float(fast_state.get(k, 0.5)) for k in FAST_STATE_KEYS}
        self.assigned_gain = assigned_gain      # хранится ОТДЕЛЬНО и в ценность из опыта не входит
        self.effects: list[dict[str, Any]] = []
        self.attempts: list[dict[str, Any]] = []
        self.need: dict[str, Any] | None = None
        self.closed = False
        self.closed_by: str | None = None
        self.closing_history: list[dict[str, Any]] = []

    # --- потребность: открывается только наблюдаемым исходом неудачной попытки ---
    def observe_outcome(self, *, at_minutes: float, action: str, outcome: str,
                        state_after: Mapping[str, Any], closed_need: bool) -> dict[str, Any]:
        """Одна попытка: измеряем состояние до и после, копим эффект, ведём историю."""
        before = dict(self.fast_state)
        effect = measure_effect(before, state_after)
        self.fast_state = {k: float(state_after.get(k, before.get(k, 0.5))) for k in FAST_STATE_KEYS}
        self.effects.append(effect)
        self.attempts.append({
            "at_minutes": at_minutes, "action": action, "outcome": outcome,
            "effect": effect, "closed_need": bool(closed_need),
        })
        self.closing_history.append({"action": action, "closed_need": bool(closed_need)})
        if outcome == "refused" and self.need is None and not self.closed:
            self.need = {
                "id": f"need-{self.subject}", "section": "lesson-language",
                "opened_at": at_minutes, "attempt_source": "own_failed_attempt",
                "failed_kind": "refused_by_environment", "resolved": False, "resolved_by": None,
            }
        if closed_need and self.need is not None and not self.need.get("resolved"):
            self.need["resolved"] = True
            self.need["resolved_by"] = action
        rec = {"at_minutes": at_minutes, "action": action, "outcome": outcome,
               "effect_value": effect["value"], "matter_value_so_far": self.value(),
               "assigned_gain": self.assigned_gain, "need_open": bool(self.need and not self.need.get("resolved"))}
        return rec

    def value(self) -> float:
        """Ценность дела ИЗ ОПЫТА: среднее измеренных эффектов попыток."""
        return average_value(self.effects)

    def nominal_value(self) -> float | None:
        """Назначенная ценность — отдельно, для контроля."""
        return self.assigned_gain

    def learned_closing(self) -> list[str]:
        return learned_closing_actions(self.closing_history)

    def close(self, *, by: str) -> None:
        self.closed = True
        self.closed_by = by

    def summary(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "attempts": len(self.attempts),
            "value_from_experience": self.value(),
            "assigned_gain": self.assigned_gain,
            "effects": list(self.effects),
            "need_opened": self.need is not None,
            "need_resolved": bool(self.need and self.need.get("resolved")),
            "closed": self.closed, "closed_by": self.closed_by,
            "learned_closing_actions": self.learned_closing(),
            "closing_history": list(self.closing_history),
        }
