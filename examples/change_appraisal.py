"""One synthetic change, identical consequences, different independently learned priorities."""
from __future__ import annotations

import asyncio
import runpy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from kristina_brain.affect_shadow import Episode
from kristina_brain.change_appraisal import Comparison, History, Notice, Outcome, replay
from kristina_brain.preference_change import Position
from kristina_brain.self_appraisal import Action
from kristina_brain.self_inquiry import Tick
from kristina_brain.value_learning import Review, Tradeoff

CONTROL = runpy.run_path(str(Path(__file__).with_name("self_change.py")))
DEMO, day = CONTROL["DEMO"], CONTROL["day"]
OWNER = DEMO["OWNER"]
CLOCK = (Tick(day(52), "free"), Tick(day(54), "free"))


def priorities(clarity: int) -> tuple[Review, ...]:
    """Four independent, earlier personal comparisons. No goal weight or verdict is supplied."""
    result = []
    for i in range(1, 5):
        event = Episode(OWNER.scope, f"priority-{i}", day(i), ())
        act = Action(event, OWNER.observer, "visitor", True, "study")
        pair = Tradeoff(act, "break", "clarity", "rest", True)
        later = day(i) + timedelta(hours=1)
        preferred = "study" if i <= clarity else "break"
        result.append(Review(pair, OWNER.observer, 1, f"priority-review-{i}", later, later,
                             Position(frozenset({preferred}))))
    return tuple(result)


def consequences(notice: Notice) -> Comparison:
    return Comparison(notice, OWNER.observer, 1, "consequences-1", day(53), day(53),
                      (Outcome("clarity", 0.2, 0.8), Outcome("rest", 0.8, 0.2)))


async def main() -> None:
    async with DEMO["scenario"]() as scene:
        data = History(scene.log, CONTROL["EVENT"], CONTROL["PLAN"], (replace(scene.budget, limit=None),),
                       CONTROL["history"]("up"), scene.marks, (scene.accepted,))
        first = await replay(scene.engine, data, ticks=CLOCK, at=day(53))
        reflection, = first.reflections
        print("Обнаружено", reflection.notice.change.axis, reflection.notice.change.direction)
        print("До оценки последствий", reflection.current)
        comparison = consequences(reflection.notice)
        for n in (3, 1, 2, None):
            earlier = priorities(n) if n is not None else ()
            result = await replay(scene.engine, data, ticks=CLOCK, at=day(55),
                                  preferences=earlier, comparisons=(comparison,))
            appraisal = result.reflections[0].current
            assert appraisal is not None
            print("Выбор ясности из четырёх", n, "оценка", appraisal.score, appraisal.attitude)


if __name__ == "__main__":
    asyncio.run(main())
