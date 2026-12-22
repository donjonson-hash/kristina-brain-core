"""Two independently noticed conflicts, then a separate evaluation of the next step."""
from __future__ import annotations

import asyncio
import runpy
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

from kristina_brain.engine import BrainEngine
from kristina_brain.self_inquiry import Tick
from kristina_brain.self_standards import Attempt, Forecast, Position, Question, Source, replay

DEMO = runpy.run_path(str(Path(__file__).with_name("direction_gap.py")))
PREVIOUS, day = DEMO["PREVIOUS"], DEMO["day"]


@asynccontextmanager
async def scenario() -> AsyncIterator[tuple[BrainEngine, Source, str]]:
    async with PREVIOUS["scenario"]() as scene:
        row = PREVIOUS["forecast"](scene.target)
        plans = tuple(DEMO["opportunity"](row, i) for i in (57, 61))
        facts = tuple(DEMO["choose"](plan.scene, i, deadline=True) for plan, i in zip(plans, (58, 62), strict=True))
        clock = (*DEMO["CLOCK"], Tick(day(66), "free"), Tick(day(70), "free"))
        data = Source(scene.history, clock, scene.preferences, (scene.target.comparison,), (row,), plans, facts)
        yield scene.engine, data, row.basis


def forecast(question: Question, chance: float = 1.0) -> Forecast:
    return Forecast(question, question.formation.outlook.author, "standards-1", 1, day(65), day(65),
                    "one-session", "split-session", Attempt(0.6, 0.02), Attempt(0.4, 0.02), Attempt(chance, 0.02), capacity=0.5, limit=0.3)


async def main() -> None:
    async with scenario() as (engine, data, key):
        origin = await replay(engine, data, outlook_basis=key, at=day(65))
        question = origin.question
        assert question is not None
        print("Цель", question.aspiration, "промежуточное требование", question.step)
        base = forecast(question)
        for row in (forecast(question, 0.8), forecast(question, 0.9),
                    replace(base, method=Attempt(0.9, 0.02)), base):
            result = await replay(engine, data, outlook_basis=key, at=day(67), forecasts=(row,))
            item = result.current
            assert item is not None
            print({o.path: round(o.net, 3) for o in item.options if o.net is not None},
                  item.choice.path if item.choice else item.reason,
                  "принятие себя", result.stance("self_acceptance"))
        assert item is not None and item.forecast == base
        accepted = Position(item, base.author, "self_acceptance", True, "accept-1", 1, day(67), day(67))
        pursuit = Position(item, base.author, "pursuit", True, "continue-1", 1, day(68), day(68))
        later = await replay(engine, data, outlook_basis=key, at=day(69), forecasts=(base,),
                             positions=(accepted, pursuit))
        print("Отдельные свидетельства", later.stance("self_acceptance"), later.stance("pursuit"), later.standard)


if __name__ == "__main__":
    asyncio.run(main())
