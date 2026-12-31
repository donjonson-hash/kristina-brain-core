"""Тесты частичного успеха и возврата, управляемого ценностью из опыта."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.connected_history import ConnectedHistory  # noqa: E402
from kristina_brain.lesson_language import TEST_COMBOS  # noqa: E402

UNKNOWN = ("зет", "на", "бун")
COMBOS = [TEST_COMBOS[0], TEST_COMBOS[1], TEST_COMBOS[2]]
D_GOOD = dict(energy=-0.02, happiness=+0.22, irritation=-0.16, anxiety=-0.11)
D_ZERO = dict(energy=0.0, happiness=0.0, irritation=0.0, anxiety=0.0)


def build(deltas, confirm, cost=0.05):
    h = ConnectedHistory(subject="t", cost=cost)
    # Первое знание даёт учитель по своей инициативе (премиса Дона,
    # PREREG-NEED-OPENS-ONLY-FROM-ACQUIRED.md §6): без него усвоенное пусто
    # и по новому условию потребность не открывается.
    h.teacher_initiative_lesson(at_minutes=-30.0)
    h.present_unknown_message(combo=UNKNOWN, at_minutes=0.0)
    h.desire_and_choice(lesson_available=True, has_skill=False, at_minutes=0.0)
    h.take_lesson(at_minutes=30.0)
    for i, (d, conf) in enumerate(zip(deltas, confirm, strict=True)):
        h.perform_attempt(at_minutes=60.0 + i * 20.0, combo=COMBOS[i % len(COMBOS)],
                          delta=d, outcome="success" if d is D_GOOD else "refused",
                          confirm_competence=conf)
    return h


def test_perform_attempt_is_recorded_with_effect_and_competence_flag() -> None:
    h = build([D_GOOD], [False])
    a = next(s for s in h.steps if s["step"] == "perform_attempt")
    assert a["correct"] is True
    assert a["competence_confirmed"] is False
    assert a["need_open"] is True
    assert a["effect"]["value"] > 0


def test_confirming_competence_closes_need() -> None:
    h = build([D_GOOD], [True])
    a = next(s for s in h.steps if s["step"] == "perform_attempt")
    assert a["competence_confirmed"] is True
    assert a["need_closed"] is True
    assert h.need_is_open() is False


def test_partial_success_keeps_need_open_but_accumulates_value() -> None:
    h = build([D_GOOD, D_ZERO, D_ZERO], [False, False, False])
    assert h.need_is_open() is True
    assert h.value() > 0.05          # ценность превысила затраты


def test_zero_effect_gives_zero_value() -> None:
    h = build([D_ZERO, D_ZERO, D_ZERO], [False, False, False])
    assert h.value() == 0.0
    assert h.need_is_open() is True


def test_return_is_driven_by_value_not_by_open_need_alone() -> None:
    """Ключевое различение: потребность открыта в обеих ветвях, возврат только там,
    где ценность превышает затраты."""
    from kristina_brain.unfinished_business import discounted_gain
    h_low = build([D_GOOD, D_ZERO, D_ZERO], [False, False, False], cost=0.05)
    h_high = build([D_GOOD, D_ZERO, D_ZERO], [False, False, False], cost=0.30)
    assert h_low.need_is_open() is True and h_high.need_is_open() is True
    assert h_low.value() == h_high.value()
    assert discounted_gain(h_low.value(), 0.0, 1) > h_low.cost      # возврат возможен
    assert discounted_gain(h_high.value(), 0.0, 1) < h_high.cost    # возврат невозможен


def test_return_does_not_happen_when_need_is_closed() -> None:
    h = build([D_GOOD, D_GOOD, D_GOOD], [True, True, True])
    assert h.need_is_open() is False
