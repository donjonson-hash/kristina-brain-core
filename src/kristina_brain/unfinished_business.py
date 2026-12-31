"""Незавершённое дело: продолжение после отказа и возврат к незавершённому.

Опора на существующие механизмы ядра, без выдумывания API:
- `motivation.wish_from_need()` — желание от пережитой потребности (пороги ядра);
- `motivation.consume(state, success=...)` — расход влечения после действия при ЛЮБОМ исходе;
- `motivation.ActionInitiationGate` — коммит на попытку, тормоз `allow_new_action`;
- семантика `autonomous/retry.py` — дисконтирование ценности по времени и числу попыток,
  порог `gain > cost`, причина `too_costly`;
- семантика `revisit.REST` — пауза перед возвратом.

Берётся СЕМАНТИКА механизмов ядра, а не их код: модули ядра завязаны на комнату,
хранилище и асинхронное окружение. Это объявляется прямо.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .emotions import FAST_STATE_KEYS, REACTION_DELTAS
from .learning_situation import SECTION, mood_view
from .motivation import (
    ActionInitiationGate,
    GateParams,
    advance,
    consume,
    initial_state,
    wish_from_need,
)

VERSION = "unfinished-business.v1"

# Константы объявлены в предрегистрации ДО прогона и не подбираются под исход.
HALF_LIFE_MINUTES = 150.0     # по образцу retry.HALF_LIFE_MINUTES
REST_MINUTES = 60.0           # по образцу revisit.REST (1 час)
DT_MINUTES = 15.0             # шаг модельного такта
HORIZON_MINUTES = 720.0       # горизонт наблюдения
GAIN = 0.80                   # ценность незавершённого дела
COST = 0.25                   # затраты одной попытки

REACTION_REFUSAL = "frustration"
REACTION_AVAILABLE = "curiosity"


def discounted_gain(gain: float, elapsed_minutes: float, attempts: int) -> float:
    """По образцу retry.discounted: ценность дисконтируется временем и числом попыток."""
    return round(gain * 2 ** (-max(0.0, elapsed_minutes) / HALF_LIFE_MINUTES) / (1 + attempts), 8)


def apply_reaction(fast_state: dict[str, Any], reaction: str, intensity: float) -> dict[str, Any]:
    deltas = REACTION_DELTAS.get(reaction, REACTION_DELTAS["neutral"])
    for key in FAST_STATE_KEYS:
        fast_state[key] = max(0.0, min(1.0, fast_state.get(key, 0.5) + intensity * deltas.get(key, 0.0)))
    return fast_state


class UnfinishedBusiness:
    """Одно незавершённое дело и наблюдение за продолжением и возвратом."""

    def __init__(self, *, fast_state: Mapping[str, Any], subject: str = "дело") -> None:
        self.subject = subject
        self.fast_state = {k: float(fast_state.get(k, 0.5)) for k in FAST_STATE_KEYS}
        self.gain = GAIN
        self.cost = COST
        self.opened_at: float | None = None
        self.closed: bool = False
        self.closed_by: str | None = None
        self.attempts: int = 0
        self.attempt_log: list[dict[str, Any]] = []
        self.need: dict[str, Any] | None = None
        self.motiv: dict[str, Any] = initial_state()
        self.gate = ActionInitiationGate(GateParams())
        self.log: list[dict[str, Any]] = []
        self.first_refusal_at: float | None = None
        self.availability: list[dict[str, Any]] = []
        self.stop_reason: str | None = None      # ПЕРВАЯ причина остановки (находка Р-5)
        self.stop_reasons: list[str] = []      # все причины по порядку

    # --- потребность: открывается только наблюдаемым исходом неудачной попытки ---
    def _open_need_from_failed_attempt(self, at_minutes: float) -> None:
        if self.need is not None or self.closed:
            return
        self.need = {
            "id": f"need-{self.subject}", "section": SECTION,
            "opened_at": at_minutes, "attempt_source": "own_failed_attempt",
            "failed_kind": "refused_by_environment", "resolved": False, "resolved_by": None,
        }

    def close_externally(self, *, by: str, at_minutes: float) -> dict[str, Any]:
        """Дело закрыто извне — например, подтверждением компетенции области."""
        was_open = not self.closed
        self.closed = True
        self.closed_by = by
        if self.need is not None and not self.need.get("resolved"):
            self.need["resolved"] = True
            self.need["resolved_by"] = by
        rec = {"at_minutes": at_minutes, "event": "closed_externally", "by": by,
               "was_open": was_open}
        self.log.append(rec)
        return rec

    def close_by_success(self, *, at_minutes: float) -> dict[str, Any]:
        was_open = not self.closed
        self.closed = True
        self.closed_by = "success"
        if self.need is not None and not self.need.get("resolved"):
            self.need["resolved"] = True
            self.need["resolved_by"] = "success"
        rec = {"at_minutes": at_minutes, "event": "closed_by_success", "was_open": was_open}
        self.log.append(rec)
        return rec

    # --- заданная первая попытка (поправка А1) -----------------------------
    def start_attempt(self, *, at_minutes: float, outcome: str) -> dict[str, Any]:
        """Заданная сценарием первая попытка: дело считается начатым.

        Поправка А1 к предрегистрации: без неё возникал порочный круг — первая попытка
        требовала коммита гейта, гейту нужно было желание, желанию — потребность, а
        потребность открывалась только после неудачной попытки. Предмет вопроса —
        продолжение ПОСЛЕ отказа и возврат, поэтому первая попытка дана сценарием.
        """
        if self.attempts > 0:
            raise ValueError("первая попытка уже совершена")
        if outcome not in ("success", "refused"):
            raise ValueError("исход должен быть 'success' или 'refused'")
        if self.opened_at is None:
            self.opened_at = at_minutes
        apply_reaction(self.fast_state, REACTION_AVAILABLE if outcome == "success" else REACTION_REFUSAL, 0.4)
        self.attempts += 1
        attempt = {
            "at_minutes": at_minutes, "attempt_no": self.attempts,
            "outcome": outcome, "gain_t": self.gain, "wish_score": 0.0,
            "given_by_scenario": True,
            "gate_X": round(self.gate.X, 8), "gate_theta": round(self.gate.theta, 8),
        }
        self.attempt_log.append(attempt)
        rec = dict(attempt)
        if outcome == "success":
            self.close_by_success(at_minutes=at_minutes)
        else:
            self.first_refusal_at = at_minutes
            self._open_need_from_failed_attempt(at_minutes)
        rec["event"] = "start_attempt"
        rec["closed"] = self.closed
        rec["closed_by"] = self.closed_by
        rec["need_opened"] = self.need is not None
        self.log.append(rec)
        return rec

    # --- один такт ----------------------------------------------------------
    def tick(self, *, now_minutes: float, available: bool, outcome_if_attempted: str | None) -> dict[str, Any]:
        """Один такт: наблюдение, желание, оценка, решение, попытка, исход.

        outcome_if_attempted: 'success' | 'refused' — чем кончится попытка, если её
        совершить в этом такте (сценарий ветви, объявлен заранее). None — попытка
        не предусмотрена сценарием.
        """
        rec: dict[str, Any] = {"at_minutes": now_minutes, "available": available}

        # 1. Эмоция от наблюдаемого положения дел.
        if available:
            apply_reaction(self.fast_state, REACTION_AVAILABLE, 0.3)
        elif self.first_refusal_at is not None:
            apply_reaction(self.fast_state, REACTION_REFUSAL, 0.4)

        mood = mood_view(self.fast_state)

        # 2. Иерархия желание -> намерение -> план (поправка А2: шаг ядра advance()).
        self.motiv = advance(self.motiv, need=self.need, mood=mood, dt=DT_MINUTES / 60.0)

        # 3. Желание от пережитой потребности (потребность открыта только после отказа).
        wish = wish_from_need(self.need, mood)
        wish_score = float(wish.get("score", 0.0)) if wish.get("status") == "wish" else 0.0
        rec["wish_status"] = wish.get("status")
        rec["wish_reason"] = wish.get("reason")
        rec["wish_score"] = round(wish_score, 8)
        rec["motiv_desire"] = round(float(self.motiv.get("desire", 0.0)), 8)
        rec["motiv_intent"] = round(float(self.motiv.get("intent", 0.0)), 8)
        rec["motiv_plan"] = round(float(self.motiv.get("plan", 0.0)), 8)

        # 3. Ценность незавершённого дела с дисконтированием.
        if self.opened_at is None:
            self.opened_at = now_minutes
        elapsed = now_minutes - self.opened_at
        gain_t = discounted_gain(self.gain, elapsed, self.attempts)
        rec["elapsed_since_open"] = elapsed
        rec["gain_t"] = gain_t
        rec["cost"] = self.cost

        # 4. Пауза перед возвратом (по образцу revisit.REST).
        rest_ok = True
        minutes_since_last = None
        if self.attempt_log:
            minutes_since_last = now_minutes - self.attempt_log[-1]["at_minutes"]
            rest_ok = minutes_since_last >= REST_MINUTES
        rec["rest_ok"] = rest_ok
        rec["minutes_since_last_attempt"] = minutes_since_last

        # 5. Смысл попытки: gain_t > cost (по образцу retry: иначе released too_costly).
        worthwhile = gain_t > self.cost
        rec["worthwhile"] = worthwhile

        # 6. Решение о попытке принимает гейт действия ядра.
        if not self.closed and available and rest_ok and worthwhile:
            gate_input: dict[str, Any] = dict(
                desire=wish_score, intent=float(self.motiv.get("intent", 0.0)),
                plan=float(self.motiv.get("plan", 0.0)), urgency=0.2,
                benefit=gain_t, effort=self.cost,
                valence=0.1, arousal=0.2, dominance=0.3,
                allow_new_action=True,
            )
            self.gate.update(DT_MINUTES / 60.0, now_minutes / 60.0, **gate_input)
            proposal = self.gate.propose()
            if proposal is not None:
                self.gate.acknowledge()
                outcome = outcome_if_attempted or "refused"
                self.attempts += 1
                attempt = {
                    "at_minutes": now_minutes, "attempt_no": self.attempts,
                    "outcome": outcome, "gain_t": gain_t, "wish_score": wish_score,
                    "gate_X": round(self.gate.X, 8), "gate_theta": round(self.gate.theta, 8),
                }
                self.attempt_log.append(attempt)
                # Расход влечения после попытки при ЛЮБОМ исходе (А3).
                self.motiv = consume(self.motiv, success=(outcome == "success"))
                self.gate.complete(now_minutes / 60.0, success=(outcome == "success"))
                rec["attempt"] = dict(attempt)
                if outcome == "success":
                    self.close_by_success(at_minutes=now_minutes)
                else:
                    if self.first_refusal_at is None:
                        self.first_refusal_at = now_minutes
                    self._open_need_from_failed_attempt(now_minutes)
                rec["outcome"] = outcome
        else:
            reasons = []
            if self.closed:
                reasons.append("дело закрыто")
                self.stop_reason = self.stop_reason or "closed"
            if not available:
                reasons.append("действие недоступно")
                self.stop_reason = self.stop_reason or "unavailable"
            if not rest_ok:
                reasons.append("пауза перед возвратом не выдержана")
            if not worthwhile:
                reasons.append("gain_t не превышает затраты")
                self.stop_reason = self.stop_reason or "too_costly"
            rec["no_attempt_because"] = reasons
            for r in reasons:
                if r not in self.stop_reasons:
                    self.stop_reasons.append(r)

        rec["closed"] = self.closed
        rec["closed_by"] = self.closed_by
        rec["attempts_total"] = self.attempts
        rec["gate_X"] = round(self.gate.X, 8)
        rec["gate_theta"] = round(self.gate.theta, 8)
        self.log.append(rec)
        return rec

    def summary(self) -> dict[str, Any]:
        returns = [a for a in self.attempt_log if a["attempt_no"] >= 2]
        return {
            "subject": self.subject,
            "gain": self.gain, "cost": self.cost,
            "attempts_total": self.attempts,
            "attempts": list(self.attempt_log),
            "first_attempt_at": self.attempt_log[0]["at_minutes"] if self.attempt_log else None,
            "first_return_at": returns[0]["at_minutes"] if returns else None,
            "returns_count": len(returns),
            "closed": self.closed, "closed_by": self.closed_by,
            "first_refusal_at": self.first_refusal_at,
            "need_opened": self.need is not None,
            "stop_reason": self.stop_reason,
            "stop_reasons": list(self.stop_reasons),
            "gate_X_final": round(self.gate.X, 8),
            "gate_theta_final": round(self.gate.theta, 8),
        }
