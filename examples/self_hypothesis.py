"""Synthetic judgments, separate from automatic discovery and subsequent comparisons."""
from __future__ import annotations

import runpy
from pathlib import Path

from kristina_brain.self_hypothesis import Conjecture, Reflection, View, reflect
from kristina_brain.value_discovery import Comparison, Rule

CONTROL = runpy.run_path(str(Path(__file__).with_name("inquiry_return.py")))
OWNER, day = CONTROL["OWNER"], CONTROL["day"]
episode, option = CONTROL["episode"], CONTROL["option"]


def history() -> tuple[Comparison, ...]:
    studio = episode(40, "studio", option("host", 30, 1), option("kristina", 30, 1), "b")
    trip = episode(45, "trip", option("guide", 60, 3), option("kristina", 60, 3), "a")
    return (*CONTROL["history"](), studio, trip)


def judgments(theory: Conjecture) -> tuple[View, ...]:
    # Independent test inputs, never generated from counts of successful predictions.
    return (
        View(theory, OWNER.observer, 1, "reflection-1", day(38), day(38), "doubt"),
        View(theory, OWNER.observer, 2, "reflection-2", day(42), day(42), "accept"),
        View(theory, OWNER.observer, 3, "reflection-3", day(48), day(48), "reject"),
    )


def experiment() -> tuple[Reflection, ...]:
    log, clock = history(), CONTROL["ticks"]()
    initial, = reflect(OWNER, log, ticks=clock, at=day(37))
    views = judgments(initial.conjecture)
    return tuple(reflect(OWNER, log, ticks=clock, at=day(i), views=views)[0] for i in (37, 39, 41, 43, 46, 49))


if __name__ == "__main__":
    timeline = experiment()
    theory = timeline[0].conjecture
    print("Предполагаемый признак", theory.focus)
    if theory.focus == Rule("start_by", "role", 1):
        print("Иллюстрация гипотезы. Возможно, для меня важно самой назначать время, "
              "даже когда размер компании и свободное время одинаковы.")
    print("Исключения из общего правила", theory.exceptions)
    for row in timeline:
        print("За", [r.key for r in row.supporting], "Против", [r.key for r in row.opposing],
              "Личная позиция", row.position, "Версий", len(row.views))
    no_views, = reflect(OWNER, history(), ticks=CONTROL["ticks"](), at=day(3650))
    print("Без личных оценок гипотезы спустя годы", no_views.position)
