"""Synthetic independent choices for the trip from stage 11. SQLite lives in RAM."""
from __future__ import annotations

import asyncio
import runpy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

from kristina_brain.affect_shadow import Episode
from kristina_brain.preference_change import Position
from kristina_brain.self_appraisal import Action
from kristina_brain.self_knowledge import Offer, Trial, at_time
from kristina_brain.value_learning import Review, Tradeoff

DEMO = runpy.run_path(str(Path(__file__).with_name("self_readiness.py")))
OWNER, day, EVENT = DEMO["OWNER"], DEMO["day"], DEMO["EVENT"]


def choice(index: int, inquiry: bool, price: float, *, refused_for_cost: bool | None = None) -> Trial:
    when = day(index)
    offer = Offer("trip", when - timedelta(hours=1), price, 0.9, True, "free")
    aim, other = ("consider", "pause") if inquiry else ("pause", "consider")
    protected, forgone = ("inquiry", "rest") if inquiry else ("rest", "inquiry")
    event = Episode(OWNER.scope, f"choice-{index}", when, ())
    action = Action(event, OWNER.observer, "visitor", True, aim)
    tradeoff = Tradeoff(action, other, protected, forgone, True)
    later = when + timedelta(hours=2)
    review = Review(tradeoff, OWNER.observer, 1, f"appraisal-{index}", later, later,
                    Position(frozenset({aim})))
    return Trial(offer, review, refused_for_cost)


def history() -> tuple[Trial, ...]:
    matched = tuple(choice(i, i != 14, 0.0) for i in range(10, 16))
    return (*matched, choice(16, True, 0.40), choice(17, True, 0.50),
            choice(18, False, 0.67, refused_for_cost=True))


async def main() -> None:
    async with DEMO["scenario"]() as scene:
        budget = replace(scene.budget, limit=None)
        for i in (52, 54, 56, 3706):
            result = await at_time(scene.engine, scene.log, event=EVENT, at=day(i),
                                   budgets=[budget], trials=history(), marks=scene.marks, signals=[scene.accepted])
            assert result.estimate and result.costs and result.source.experience
            print(day(i).date(), "V", result.estimate.value,
                  f"L ∈ [{result.estimate.accepted}, {result.estimate.refused})",
                  "H", result.source.experience.view.burden, "C", round(result.costs[0], 3), result.status)


if __name__ == "__main__":
    asyncio.run(main())
