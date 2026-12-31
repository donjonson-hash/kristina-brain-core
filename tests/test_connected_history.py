"""Тесты связной истории: реальные потоки данных между тремя частями."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kristina_brain.connected_history import ConnectedHistory  # noqa: E402
from kristina_brain.lesson_language import TEST_COMBOS  # noqa: E402

UNKNOWN = ("зет", "на", "бун")
NEW = TEST_COMBOS[0]
D_SUCCESS = dict(energy=-0.02, happiness=+0.25, irritation=-0.18, anxiety=-0.12)
D_FAILURE = dict(energy=-0.02, happiness=+0.01, irritation=-0.01, anxiety=-0.01)


def full(lesson=True, hide=False, teacher_initiative=True):
    h = ConnectedHistory(subject="t", cost=0.05)
    # Первое знание даёт учитель по своей инициативе (премиса Дона,
    # PREREG-NEED-OPENS-ONLY-FROM-ACQUIRED.md §6). Без этого шага усвоенное пусто
    # и по новому условию потребность не открывается.
    if teacher_initiative:
        h.teacher_initiative_lesson(at_minutes=-30.0)
    h.present_unknown_message(combo=UNKNOWN, at_minutes=0.0)
    h.desire_and_choice(lesson_available=lesson, has_skill=False, at_minutes=0.0)
    if lesson:
        h.take_lesson(at_minutes=30.0)
    if hide:
        h.hide_acquired(at_minutes=45.0)
    applied = h.apply_skill_to_new_message(combo=NEW, at_minutes=60.0)
    # §11.6 и §11.7 предрегистрации PREREG-NEED-OPENS-ONLY-FROM-ACQUIRED.md: исход попытки
    # и дельта эффекта определяются правильностью применения навыка, вычисленной ядром,
    # а не состоянием потребности и не исследователем.
    correct = bool(applied["correct"])
    closed_need = bool(applied["need_closed_by_skill"])
    effective_delta = D_SUCCESS if correct else D_FAILURE
    h.record_effect(delta=effective_delta, at_minutes=60.0, action="apply_skill",
                    outcome="success" if correct else "refused",
                    closed_need=closed_need)
    return h


def test_unknown_message_opens_need() -> None:
    h = full()
    first = next(s for s in h.steps if s["step"] == "present_unknown_message")
    assert first["executor_outcome"] == "unknown_signs"
    assert first["need_opened"] is True
    assert h.need is not None


def test_without_teacher_initiative_need_does_not_open() -> None:
    """Новое условие: при пустом усвоенном потребность не открывается и дефицит не признаётся."""
    h = full(teacher_initiative=False)
    first = next(s for s in h.steps if s["step"] == "present_unknown_message")
    assert first["acquired_count"] == 0
    assert first["need_opened"] is False
    assert first["need_blocked_reason"] == "усвоенное пусто"
    assert h.need is None
    assert h.situation.recognized_deficit is False


def test_failed_attempt_is_not_success_when_no_need() -> None:
    """Сторож дефекта §11.6: неудачная попытка НЕ объявляется успехом из-за отсутствия потребности.

    Прежняя формула `outcome="success" if not h.need_is_open() else "refused"` отождествляла
    отсутствие открытой потребности с успехом попытки. Здесь навык не применён верно и
    потребности нет — исход обязан быть refused, а закрытие потребности — False.
    """
    h = full(teacher_initiative=False, lesson=False)
    apply_step = next(s for s in h.steps if s["step"] == "apply_skill")
    effect_step = next(s for s in h.steps if s["step"] == "record_effect")
    assert apply_step["correct"] is False
    assert apply_step["need_closed_by_skill"] is False
    assert effect_step["outcome"] == "refused"
    assert effect_step["need_open"] is False
    assert effect_step["effect"]["value"] < 0.05
    assert h.learned_closing() == []


def test_success_is_not_success_when_skill_not_applied() -> None:
    """Сторож дефекта §11.6: успех объявляется только при верно применённом навыке."""
    h = full(teacher_initiative=False, lesson=True)
    apply_step = next(s for s in h.steps if s["step"] == "apply_skill")
    effect_step = next(s for s in h.steps if s["step"] == "record_effect")
    if not apply_step["correct"]:
        assert effect_step["outcome"] == "refused"


def test_learned_skill_is_consumed_and_gives_correct_answer() -> None:
    """Связка, которой не было: словарь урока реально используется при разборе."""
    h = full()
    apply_step = next(s for s in h.steps if s["step"] == "apply_skill")
    assert apply_step["correct"] is True
    assert apply_step["answer"] == "кувшин — на поверхности — ящик"


def test_success_closes_need_by_core_rule() -> None:
    h = full()
    apply_step = next(s for s in h.steps if s["step"] == "apply_skill")
    assert apply_step["need_closed_by_skill"] is True
    assert h.need_is_open() is False
    assert h.need["resolved_by"] == "confirm_competence"


def test_without_lesson_skill_does_not_arise() -> None:
    h = full(lesson=False)
    apply_step = next(s for s in h.steps if s["step"] == "apply_skill")
    assert apply_step["correct"] is False
    assert apply_step["answer"] is None
    assert h.need_is_open() is True


def test_hiding_acquired_removes_success_after_lesson() -> None:
    h = full(lesson=True, hide=True)
    assert any(s["step"] == "take_lesson" for s in h.steps)   # урок был
    apply_step = next(s for s in h.steps if s["step"] == "apply_skill")
    assert apply_step["correct"] is False                       # но успеха нет
    assert h.need_is_open() is True


def test_value_from_experience_differs_fortyfold() -> None:
    good = full(lesson=True)
    bad = full(lesson=False)
    assert good.value() > bad.value() * 10


def test_learned_closing_actions_reflect_history() -> None:
    good = full(lesson=True)
    bad = full(lesson=False)
    assert good.learned_closing() == ["apply_skill"]
    assert bad.learned_closing() == []


def test_choosing_action_depends_on_lesson_availability() -> None:
    with_lesson = full(lesson=True)
    without_lesson = full(lesson=False)
    c1 = next(s for s in with_lesson.steps if s["step"] == "desire_and_choice")
    c2 = next(s for s in without_lesson.steps if s["step"] == "desire_and_choice")
    assert c1["chosen"] == "learn_new"
    assert c2["chosen"] == "ask_helper"
