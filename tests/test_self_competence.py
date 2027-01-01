"""Тесты: компетенцию подтверждает само ядро по своей истории исходов."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.connected_history import ConnectedHistory  # noqa: E402
from kristina_brain.lesson_language import TEST_COMBOS  # noqa: E402
from kristina_brain.self_competence import (  # noqa: E402
    COMPETENCE_THRESHOLD,
    MIN_ATTEMPTS,
    SelfCompetence,
    competence_from_history,
)

UNKNOWN = ("зет", "на", "бун")
COMBOS = [TEST_COMBOS[0], TEST_COMBOS[1], TEST_COMBOS[2]]
D_GOOD = dict(energy=-0.02, happiness=+0.22, irritation=-0.16, anxiety=-0.11)
D_ZERO = dict(energy=0.0, happiness=0.0, irritation=0.0, anxiety=0.0)


def build(outcomes, threshold=COMPETENCE_THRESHOLD):
    h = ConnectedHistory(subject="t", cost=0.05)
    comp = SelfCompetence(min_attempts=MIN_ATTEMPTS, threshold=threshold)
    # Первое знание даёт учитель по своей инициативе (премиса Дона,
    # PREREG-NEED-OPENS-ONLY-FROM-ACQUIRED.md §6): без него усвоенное пусто
    # и по новому условию потребность не открывается.
    h.teacher_initiative_lesson(at_minutes=-30.0)
    h.present_unknown_message(combo=UNKNOWN, at_minutes=0.0)
    h.desire_and_choice(lesson_available=True, has_skill=False, at_minutes=0.0)
    h.take_lesson(at_minutes=30.0)
    for i, ok in enumerate(outcomes):
        h.perform_attempt_self_confirmed(at_minutes=60.0 + i * 20.0, combo=COMBOS[i % len(COMBOS)],
                                         delta=(D_GOOD if ok else D_ZERO),
                                         outcome=("success" if ok else "refused"),
                                         competence=comp)
    return h, comp


def test_core_confirms_on_steady_success() -> None:
    h, comp = build([True, True, True])
    assert comp.success_rate() == 1.0
    assert comp.decide()["decision_confirm"] is True
    assert h.need_is_open() is False
    assert h.need_closed_by == "core_own_outcome_history"


def test_core_does_not_confirm_on_partial_success_at_high_threshold() -> None:
    h, comp = build([True, False, False])
    assert comp.success_rate() == 0.33333333
    assert comp.decide()["decision_confirm"] is False
    assert h.need_is_open() is True
    assert h.need_closed_by is None


def test_core_confirms_same_partial_success_at_low_threshold() -> None:
    """Решающее различение: та же история исходов, другой порог — другой исход."""
    h, comp = build([True, False, False], threshold=0.3)
    assert comp.success_rate() == 0.33333333
    assert comp.decide()["decision_confirm"] is True
    assert h.need_is_open() is False


def test_core_does_not_confirm_on_failures() -> None:
    h, comp = build([False, False, False])
    assert comp.success_rate() == 0.0
    assert comp.decide()["decision_confirm"] is False
    assert h.need_is_open() is True
    assert h.value() == 0.0


def test_declared_outcome_not_parse_correctness_feeds_history() -> None:
    """Поправка А1: в историю ядра идёт объявленный исход, а не правильность разбора."""
    h, comp = build([False, False, False])
    attempts = [s for s in h.steps if s["step"] == "perform_attempt_self_confirmed"]
    assert all(a["correct"] is True for a in attempts)      # разбор верен (навык усвоен)
    assert comp.success_rate() == 0.0                       # но успехов в истории нет


def test_decision_basis_is_core_own_history() -> None:
    h, comp = build([True, True, True])
    assert comp.decide()["decided_by"] == "core_own_outcome_history"


def test_competence_from_history_pure_function() -> None:
    assert competence_from_history([True, True, True])["decision_confirm"] is True
    assert competence_from_history([True, False, False])["decision_confirm"] is False
    assert competence_from_history([True, False, False], threshold=0.3)["decision_confirm"] is True
    assert competence_from_history([])["decision_confirm"] is False   # нет попыток — нет решения
