"""Two chances to make a promise to oneself. No public decision or execution."""
from __future__ import annotations

import asyncio
import runpy
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from kristina_brain.direction_gap import Prospect
from kristina_brain.engine import BrainEngine
from kristina_brain.self_inquiry import Tick
from kristina_brain.self_promise import Answer, Report, Review, Terms, Wish, replay
from kristina_brain.self_standards import Forecast, Position, Source

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("self_regard.py")))
DEMO, day = PREVIOUS["DEMO"], PREVIOUS["day"]


def hour(plan: Prospect, offset: int) -> datetime:
    return plan.scene.at + timedelta(hours=offset)


def proposal(plan: Prospect) -> Terms:
    actor = plan.scene.study.observer
    wish = Wish(plan, actor, "pause", f"wish-{plan.scene.event}", hour(plan, 1), hour(plan, 1))
    return Terms(wish, actor, f"offer-{plan.scene.event}", hour(plan, 2), hour(plan, 2), hour(plan, 10),
                 benefit=0.7, burden=0.3, cost=0.05)


def answer(review: Review, choice: Literal["accept", "decline"]) -> Answer:
    plan = review.terms.wish.prospect
    return Answer(review, review.terms.author, f"answer-{plan.scene.event}", hour(plan, 4), hour(plan, 4), choice, True)


@dataclass(frozen=True)
class Scene:
    engine: BrainEngine
    data: Source
    forecast: Forecast
    acceptance: Position

    async def read(self, terms: Terms, *answers: Answer, at: datetime | None = None) -> Report:
        return await replay(self.engine, self.data, at=at or day(80), wish=terms.wish, terms=terms, answers=answers,
                            forecasts=(self.forecast,), positions=(self.acceptance,))


@asynccontextmanager
async def scenario() -> AsyncIterator[Scene]:
    async with PREVIOUS["scenario"]() as scene:
        third = scene.source.prospects[-1]
        fourth = DEMO["opportunity"](scene.source.outlooks[0], 76)
        ticks = tuple(Tick(hour(p, i), "free") for p in (third, fourth) for i in (3, 5))
        data = replace(scene.source, ticks=(*scene.source.ticks, *ticks), prospects=(*scene.source.prospects, fourth))
        yield Scene(scene.engine, data, scene.forecast, scene.acceptance)


async def main() -> None:
    async with scenario() as scene:
        for plan in scene.data.prospects[-2:]:
            terms = proposal(plan)
            initial = await scene.read(terms, at=hour(plan, 4))
            review = initial.review
            assert review is not None and review.net is not None and initial.promise is None
            print(plan.scene.event, "доверие", review.trust, "выигрыш", round(review.net, 3),
                  "до личного ответа", initial.status)
            # Separate synthetic attestations, never derived from the numerical score.
            declined = await scene.read(terms, answer(review, "decline"))
            print("При отказе", declined.status)
            if plan == scene.data.prospects[-1]:
                accepted = await scene.read(terms, answer(review, "accept"))
                print("При согласии", accepted.status, accepted.promise)


if __name__ == "__main__":
    asyncio.run(main())
