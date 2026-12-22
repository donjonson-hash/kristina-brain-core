"""Synthetic daily replay. Russian phrasing is an offline display of structured records."""
from __future__ import annotations

import runpy
from datetime import timedelta
from pathlib import Path

from kristina_brain.self_inquiry import Entry, Question, Tick, replay
from kristina_brain.value_discovery import Comparison, Rule

CONTROL = runpy.run_path(str(Path(__file__).with_name("value_discovery.py")))
OWNER, day = CONTROL["OWNER"], CONTROL["day"]
episode, option = CONTROL["episode"], CONTROL["option"]


def history() -> tuple[Comparison, ...]:
    concert = episode(6, "concert", option("organizer", 25, 3), option("kristina", 60, 1), "a")
    return (*CONTROL["history"](), concert)


def experiment() -> tuple[Entry, ...]:
    # The cadence and trigger are constant. No question, topic or preferred answer is supplied.
    ticks = (Tick(day(i) + timedelta(hours=12), "free") for i in range(1, 9))
    return replay(OWNER, history(), ticks=ticks)


def label(rule: Rule) -> str:
    labels = {
        Rule("start_by", "role", 1): "самой назначать время",
        Rule("company", "number", -1): "быть в меньшей компании",
        Rule("minutes_left", "number", 1): "оставить больше свободного времени",
    }
    return labels.get(rule, f"{rule.field} ({rule.direction:+d})")


def render(question: Question) -> str:
    if question.kind == "distinguish":
        options = [label(rule) for rule in question.focus]
        return "Что для меня важнее — " + ", ".join(options[:-1]) + " или " + options[-1] + "?"
    focus = label(question.focus[0])
    if question.kind == "pattern":
        return f"Почему в разных обстоятельствах мне важно {focus}?"
    if question.kind == "tradeoff":
        other = [label(rival) for _, rival in question.contrasts]
        return f"Почему мне оказалось важнее {focus}, чем " + " или ".join(other) + "?"
    return f"Если мне важно {focus}, почему на этот раз я предпочла другой вариант?"


if __name__ == "__main__":
    for entry in experiment():
        print(entry.tick.at.date(), entry.state)
        if entry.question is not None:
            print(render(entry.question))
            print("Основания", [(item.event, item.context) for item in entry.question.grounds])
        elif entry.pending is not None:
            print("Прогноз подтвердился. Вопрос о причине остаётся открытым.")
