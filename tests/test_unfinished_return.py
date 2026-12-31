"""Тесты незавершённого дела: продолжение после отказа и возврат.

Проверяют объявленные правила: открытие потребности только после неудачной
попытки, дисконтирование ценности, паузу перед возвратом, порог gain_t > cost,
конечность повторов и отрицательные контроли. Все тесты локальные.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.unfinished_business import (  # noqa: E402
    HALF_LIFE_MINUTES,
    UnfinishedBusiness,
    discounted_gain,
)

BASE = dict(energy=0.7, happiness=0.5, curiosity=0.8, anxiety=0.1,
            loneliness=0.2, creativity=0.5, irritation=0.1)


def fresh(subject="т"):
    return UnfinishedBusiness(fast_state=BASE, subject=subject)


def test_discounted_gain_halves_at_half_life_and_divides_by_attempts() -> None:
    assert discounted_gain(0.8, 0.0, 0) == 0.8
    assert discounted_gain(0.8, HALF_LIFE_MINUTES, 0) == 0.4
    assert discounted_gain(0.8, 0.0, 1) == 0.4          # попытка делит ценность пополам


def test_need_opens_only_after_refused_own_attempt() -> None:
    b = fresh()
    assert b.need is None
    b.start_attempt(at_minutes=0.0, outcome="success")
    assert b.need is None                                # успех не открывает потребность
    b2 = fresh("т2")
    b2.start_attempt(at_minutes=0.0, outcome="refused")
    assert b2.need is not None and b2.need["resolved"] is False
    assert b2.first_refusal_at == 0.0


def test_success_closes_business_and_no_need() -> None:
    b = fresh()
    b.start_attempt(at_minutes=0.0, outcome="success")
    assert b.closed is True and b.closed_by == "success"
    assert b.need is None


def test_advance_develops_hierarchy_so_gate_can_commit() -> None:
    """Без шага иерархии advance() гейт не коммитит: plan=0 < min_plan."""
    b = fresh()
    b.start_attempt(at_minutes=0.0, outcome="refused")
    for i in range(1, 8):
        b.tick(now_minutes=i * 15.0, available=True, outcome_if_attempted="success")
    assert float(b.motiv.get("plan", 0.0)) > 0.0
    assert float(b.motiv.get("intent", 0.0)) > 0.0


def test_rest_pause_blocks_return_before_rest_minutes() -> None:
    b = fresh()
    b.start_attempt(at_minutes=0.0, outcome="refused")
    rec = b.tick(now_minutes=15.0, available=True, outcome_if_attempted="success")
    assert rec["rest_ok"] is False
    assert "пауза перед возвратом не выдержана" in rec["no_attempt_because"]


def test_return_happens_when_available_soon_after_refusal() -> None:
    b = fresh()
    b.start_attempt(at_minutes=0.0, outcome="refused")
    for i in range(1, 8):
        b.tick(now_minutes=i * 15.0, available=True, outcome_if_attempted="success")
    assert b.attempts >= 2                              # возврат состоялся
    assert b.closed is True and b.closed_by == "success"


def test_no_return_when_available_too_late_value_below_cost() -> None:
    """Если действие стало доступно поздно, ценность уже ниже затрат — возврата нет."""
    b = fresh()
    b.start_attempt(at_minutes=0.0, outcome="refused")
    for i in range(1, 48):
        now = i * 15.0
        b.tick(now_minutes=now, available=(now >= 150.0), outcome_if_attempted="success")
    assert b.attempts == 1                              # только заданная первая попытка
    assert b.closed is False


def test_external_close_before_return_stops_any_return() -> None:
    """Отрицательный контроль: дело закрыто извне до первого возможного возврата."""
    b = fresh()
    b.start_attempt(at_minutes=0.0, outcome="refused")
    b.close_externally(by="external_close", at_minutes=45.0)
    for i in range(1, 20):
        b.tick(now_minutes=i * 15.0, available=True, outcome_if_attempted="success")
    assert b.attempts == 1
    assert b.closed is True and b.closed_by == "external_close"
    assert b.need["resolved"] is True


def test_unavailable_action_is_recorded_as_unavailability_not_refusal() -> None:
    b = fresh()
    b.start_attempt(at_minutes=0.0, outcome="refused")
    for i in range(1, 12):
        b.tick(now_minutes=i * 15.0, available=False, outcome_if_attempted="success")
    assert b.attempts == 1
    assert b.stop_reason == "unavailable"
    reasons = [t.get("no_attempt_because") for t in b.log if t.get("no_attempt_because")]
    assert any("действие недоступно" in r for r in reasons)


def test_repeat_attempts_are_finite() -> None:
    """Повторы не бесконечны: влечение расходуется после каждой попытки при любом исходе."""
    b = fresh()
    b.start_attempt(at_minutes=0.0, outcome="refused")
    for i in range(1, 48):
        b.tick(now_minutes=i * 15.0, available=True, outcome_if_attempted="refused")
    assert b.attempts < 48                              # не каждый такт
    assert b.closed is False                            # отказы не закрывают дело
