"""Independent changes in price tolerance and equal-cost preferences. Synthetic, in memory."""
from __future__ import annotations

import asyncio
import runpy
from dataclasses import replace
from pathlib import Path
from typing import Literal

from kristina_brain.self_change import Plan, at_time
from kristina_brain.self_knowledge import Trial

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("self_knowledge.py")))
DEMO, day, choice, EVENT = PREVIOUS["DEMO"], PREVIOUS["day"], PREVIOUS["choice"], PREVIOUS["EVENT"]
PLAN = Plan(day(8), day(19), day(28))
Branch = Literal["single", "up", "exception", "down", "value"]


def history(branch: Branch) -> tuple[Trial, ...]:
    old: tuple[Trial, ...] = PREVIOUS["history"]()
    if branch == "single":
        return (*old, choice(20, True, 0.80), choice(29, True, 0.40))
    reverse = branch == "value"
    equal = tuple(choice(i, (i != 24) != reverse, 0) for i in range(22, 28))
    check = tuple(choice(i, not reverse, 0) for i in range(31, 34))
    if branch == "down":
        lower, upper, price, accept = 0.2, 0.35, 0.40, False
    elif branch == "value":
        lower, upper, price, accept = 0.5, 0.67, 0.40, True
    else:
        lower, upper, price, accept = 0.8, 0.9, 0.75, branch == "up"
    return (*old, choice(20, True, lower), choice(21, False, upper, refused_for_cost=True),
            *equal, choice(30, accept, price, refused_for_cost=not accept), *check)


async def main() -> None:
    async with DEMO["scenario"]() as scene:
        branches: tuple[Branch, ...] = ("single", "up", "exception", "down", "value")
        for branch in branches:
            result = await at_time(scene.engine, scene.log, event=EVENT, at=day(52), plan=PLAN,
                                   budgets=[replace(scene.budget, limit=None)], trials=history(branch),
                                   marks=scene.marks, signals=[scene.accepted])
            assert result
            print(branch, "предел", result.limit.direction, result.limit.verdict,
                  "ценность", result.before.value, result.candidate.value, result.value.verdict,
                  "общая история", result.pooled.status, "при новом пределе", result.projected_status)


if __name__ == "__main__":
    asyncio.run(main())
