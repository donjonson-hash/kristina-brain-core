"""Synthetic continuation of the scheduling experiment. No model or agent is invoked."""
from __future__ import annotations

import runpy
from datetime import timedelta
from pathlib import Path

from kristina_brain.inquiry_return import Review, revisit
from kristina_brain.self_inquiry import Tick
from kristina_brain.value_discovery import Comparison

CONTROL = runpy.run_path(str(Path(__file__).with_name("self_inquiry.py")))
OWNER, day = CONTROL["OWNER"], CONTROL["day"]
episode, option = CONTROL["episode"], CONTROL["option"]


def history() -> tuple[Comparison, ...]:
    # Same group size and free time. Only who sets the time differs.
    meeting = episode(36, "meeting", option("kristina", 40, 2), option("host", 40, 2), "a")
    return (*CONTROL["history"](), meeting)


def ticks() -> tuple[Tick, ...]:
    return tuple(Tick(day(i) + timedelta(hours=12), "free") for i in range(1, 39))


def experiment() -> Review:
    return revisit(OWNER, history(), ticks=ticks())


def paired_control(delay: int) -> tuple[int, int]:
    """Count returns to the scheduling tradeoff with and without a distinguishing feature."""
    if delay < 3:
        raise ValueError("the continuation must follow the concert on day 6")
    index = 4 + delay
    clock = (*ticks()[:6], Tick(day(index - 1) + timedelta(hours=18), "free"),
             Tick(day(index) + timedelta(hours=12), "free"))

    def count(setter: str) -> int:
        meeting = episode(index, "meeting", option("kristina", 40, 2), option(setter, 40, 2), "a")
        trial = revisit(OWNER, (*CONTROL["history"](), meeting), ticks=clock)
        return sum(v.origin.question.kind == "tradeoff" for v in trial.returns)

    return count("host"), count("kristina")


if __name__ == "__main__":
    result = experiment()
    for visit in result.returns:
        print(visit.origin.asked_at.date(), "→", visit.tick.at.date())
        print(CONTROL["render"](visit.origin.question))
        print("Новые основания", [(m.event, m.context) for m in visit.grounds])
        print("Сопоставление", [(rule.field, sign) for rule, sign in visit.perspective.signs])
    print("Вопросов без установленной причины", len(result.open_questions))
    print("Дней с момента вопроса | различие | совпадение")
    for delay in (3, 32, 365, 3650):
        print(delay, *paired_control(delay), sep=" | ")
