"""Synthetic forecasts for one change in an in-memory study."""
from __future__ import annotations

import asyncio
import runpy
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from kristina_brain.change_appraisal import Appraisal, History, replay
from kristina_brain.engine import BrainEngine
from kristina_brain.self_direction import Outlook, Route, at_time
from kristina_brain.self_inquiry import Tick
from kristina_brain.value_learning import Review

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("change_appraisal.py")))
DEMO, CONTROL, day = PREVIOUS["DEMO"], PREVIOUS["CONTROL"], PREVIOUS["day"]
CLOCK = (*PREVIOUS["CLOCK"], Tick(day(56), "free"))


@dataclass(frozen=True)
class Scene:
    engine: BrainEngine
    history: History
    preferences: tuple[Review, ...]
    target: Appraisal


@asynccontextmanager
async def scenario(clarity: int = 1) -> AsyncIterator[Scene]:
    async with DEMO["scenario"]() as scene:
        data = History(scene.log, CONTROL["EVENT"], CONTROL["PLAN"], (replace(scene.budget, limit=None),),
                       CONTROL["history"]("up"), scene.marks, (scene.accepted,))
        first = await replay(scene.engine, data, ticks=CLOCK, at=day(53))
        comparison = PREVIOUS["consequences"](first.reflections[0].notice)
        prior = PREVIOUS["priorities"](clarity)
        report = await replay(scene.engine, data, ticks=CLOCK, at=day(55),
                              preferences=prior, comparisons=(comparison,))
        target = report.reflections[0].current
        assert target is not None
        yield Scene(scene.engine, data, prior, target)


def forecast(target: Appraisal, chances: tuple[float, float, float] = (0.1, 0.1, 0.9)) -> Outlook:
    return Outlook(target, target.comparison.author, 1, "forecast-self-1", day(55), day(55),
                   (("clarity", 0.2), ("rest", 0.2)),
                   (Route("keep", chances[0], 0.02), Route("restore", chances[1], 0.02),
                    Route("combine", chances[2], 0.02)), capacity=0.5, limit=0.4)


async def show(scene: Scene, row: Outlook) -> None:
    result = await at_time(scene.engine, scene.history, ticks=CLOCK, at=day(57),
                           preferences=scene.preferences, comparisons=(scene.target.comparison,), outlooks=(row,))
    item, = result.current
    choice = item.intention
    assert scene.target.score is not None
    print(f"Оценка {scene.target.score:+.2f}", "прогноз", {r.direction: r.chance for r in row.routes},
          "выбор", (choice.direction, choice.profile, round(choice.net, 3))
          if choice and choice.net is not None else item.reason)


async def main() -> None:
    async with scenario() as scene:
        base = forecast(scene.target)
        for row in (forecast(scene.target, (0.9, 0.1, 0.1)), forecast(scene.target, (0.1, 0.9, 0.1)),
                    base, replace(base, capacity=0.01), replace(base, baseline=(("clarity", 0.8), ("rest", 0.8))),
                    forecast(scene.target, (0.6, 0.3, 0.2))):
            await show(scene, row)
    print("Одинаковый прогноз при разных личных приоритетах")
    for n in (1, 3):
        async with scenario(n) as scene:
            await show(scene, forecast(scene.target, (0.9, 0.9, 0.1)))


if __name__ == "__main__":
    asyncio.run(main())
