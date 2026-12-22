"""Same manuscript decisions, different later personal comparisons. In-memory replay only."""
from __future__ import annotations

import asyncio
import runpy
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path

from kristina_brain.engine import BrainEngine
from kristina_brain.preference_change import Position as Preference
from kristina_brain.self_inquiry import Tick
from kristina_brain.self_regard import Snapshot, capture
from kristina_brain.self_review import Observed
from kristina_brain.self_standards import Forecast, Position, Source, replay
from kristina_brain.value_discovery import Comparison

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("self_standards.py")))
DEMO, day = PREVIOUS["DEMO"], PREVIOUS["day"]


@dataclass(frozen=True)
class Scene:
    engine: BrainEngine
    source: Source
    key: str
    forecast: Forecast
    acceptance: Position

    async def snapshot(self, index: int) -> Snapshot:
        return await capture(self.engine, self.source, outlook_basis=self.key, context="manuscript",
                             at=day(index), forecasts=(self.forecast,), positions=(self.acceptance,))


@asynccontextmanager
async def scenario() -> AsyncIterator[Scene]:
    async with PREVIOUS["scenario"]() as (engine, source, key):
        initial = await replay(engine, source, outlook_basis=key, at=day(65))
        assert initial.question is not None
        estimate = PREVIOUS["forecast"](initial.question)
        report = await replay(engine, source, outlook_basis=key, at=day(67), forecasts=(estimate,))
        assert report.current is not None
        accepted = Position(report.current, estimate.author, "self_acceptance", True,
                            "accept-self", 1, day(67), day(67))
        third = DEMO["opportunity"](source.outlooks[0], 71)
        pause = DEMO["choose"](third.scene, 72, deadline=False)
        data = replace(source, ticks=(*source.ticks, Tick(day(75), "free")),
                       prospects=(*source.prospects, third), observations=(*source.observations, pause))
        yield Scene(engine, data, key, estimate, accepted)


def review(receipt: Observed, *, prefer_actual: bool) -> Comparison:
    case = receipt.case
    at = receipt.known_at + timedelta(hours=1)
    aim = case.act.aim if prefer_actual else case.alternative
    return Comparison(case, case.act.observer, 1, f"own-{case.act.event.event_id}", at, at,
                      Preference(frozenset({aim})))


async def main() -> None:
    async with scenario() as scene:
        first, second, third = scene.source.observations
        earlier = await scene.snapshot(71)
        for prefer in (False, True):
            readings = [review(f, prefer_actual=prefer) for f in (first, second)]
            result = earlier.evaluate(readings)
            print("Предпочтение сделанного", prefer, "основания самоуважения", result.respect,
                  "принятие", result.acceptance, "доверие", result.trust)
        later = await scene.snapshot(76)
        final = later.evaluate((review(first, prefer_actual=False), review(second, prefer_actual=False),
                                review(third, prefer_actual=True)))
        print("Прогноз перед каждым выбором", [p.prior.estimate for p in later.predictions])
        print("После перерыва", final.respect, final.acceptance, final.trust,
              "сохранено личных свидетельств", len(later.standards.positions))


if __name__ == "__main__":
    asyncio.run(main())
