"""Подтверждение компетенции самим ядром по собственной истории исходов.

Снимает инженерный шов, названный в карте непроверенного RESULTS-PARTIAL-SUCCESS.md:
до сих пор флаг подтверждения компетенции передавался извне, сценарием.

Опора на ядро: в нём есть собственный учёт исходов (expectations.py ведёт убеждения
{positive, negative, probability} по исходам; autonomous/reliability.py и forecast_trust.py
— доверие из опыта). Здесь ядро ведёт свою историю успехов и неудач в области и принимает
решение о подтверждении по объявленному критерию.

Объявленные инженерные константы (названы заранее, как LINK_WEIGHT в Lack-First):
MIN_ATTEMPTS и COMPETENCE_THRESHOLD. Само решение принимается по ним ядром.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

VERSION = "self-competence.v1"

MIN_ATTEMPTS = 3
COMPETENCE_THRESHOLD = 0.6


class SelfCompetence:
    """Собственная история исходов ядра в области и решение о компетенции."""

    def __init__(self, *, section: str = "lesson-language",
                 min_attempts: int = MIN_ATTEMPTS,
                 threshold: float = COMPETENCE_THRESHOLD) -> None:
        self.section = section
        self.min_attempts = int(min_attempts)
        self.threshold = float(threshold)
        self.history: list[dict[str, Any]] = []
        self.confirmed: bool = False
        self.confirmed_at_attempt: int | None = None
        self.last_decision: dict[str, Any] | None = None

    def record_outcome(self, *, action: str, success: bool, at_minutes: float) -> dict[str, Any]:
        """Записать наблюдаемый исход собственной попытки."""
        self.history.append({"action": action, "success": bool(success), "at_minutes": at_minutes})
        return {"action": action, "success": bool(success), "at_minutes": at_minutes}

    def success_rate(self) -> float:
        if not self.history:
            return 0.0
        return round(sum(1 for h in self.history if h["success"]) / len(self.history), 8)

    def attempts(self) -> int:
        return len(self.history)

    def decide(self) -> dict[str, Any]:
        """Решение ядра о подтверждении компетенции по собственной истории."""
        n = self.attempts()
        rate = self.success_rate()
        enough_attempts = n >= self.min_attempts
        enough_success = rate >= self.threshold
        decision = bool(enough_attempts and enough_success)
        if decision and not self.confirmed:
            self.confirmed = True
            self.confirmed_at_attempt = n
        self.last_decision = {
            "section": self.section,
            "attempts": n, "success_rate": rate,
            "min_attempts": self.min_attempts, "threshold": self.threshold,
            "enough_attempts": enough_attempts, "enough_success": enough_success,
            "decision_confirm": decision,
            "confirmed": self.confirmed,
            "decided_by": "core_own_outcome_history",
        }
        return dict(self.last_decision)

    def summary(self) -> dict[str, Any]:
        return {
            "section": self.section,
            "attempts": self.attempts(),
            "success_rate": self.success_rate(),
            "min_attempts": self.min_attempts,
            "threshold": self.threshold,
            "confirmed": self.confirmed,
            "confirmed_at_attempt": self.confirmed_at_attempt,
            "last_decision": self.last_decision,
            "history": list(self.history),
        }


def competence_from_history(outcomes: Sequence[bool], *, min_attempts: int = MIN_ATTEMPTS,
                            threshold: float = COMPETENCE_THRESHOLD) -> dict[str, Any]:
    """Чистая функция: решение о компетенции по последовательности исходов."""
    sc = SelfCompetence(min_attempts=min_attempts, threshold=threshold)
    for i, ok in enumerate(outcomes):
        sc.record_outcome(action="apply_skill", success=bool(ok), at_minutes=float(i))
    return sc.decide()
