"""Separate synthetic decisions about a manuscript. No live agents or model calls."""
from __future__ import annotations

import asyncio
import runpy
from dataclasses import replace
from pathlib import Path

from kristina_brain.affect_shadow import Episode
from kristina_brain.direction_gap import Projection, Prospect, replay
from kristina_brain.self_appraisal import Action
from kristina_brain.self_direction import Outlook
from kristina_brain.self_inquiry import Tick
from kristina_brain.self_review import Observed, Opportunity, Option
from kristina_brain.value_discovery import Contrast

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("self_direction.py")))
day = PREVIOUS["day"]
CLOCK = (*PREVIOUS["CLOCK"], Tick(day(60), "free"), Tick(day(64), "free"))


def opportunity(row: Outlook, index: int = 57) -> Prospect:
    origin = row.target.comparison.notice.change.target.forecast.scene
    scene = Opportunity(origin.study, f"chapter-{index}", origin.recipient, "manuscript", day(index),
                        Option("continue", (("pages", 4), ("break_minutes", 0))),
                        Option("pause", (("pages", 2), ("break_minutes", 30))))
    return Prospect(scene, row.basis, f"projection-{index}", day(index),
                    Projection("continue", (("clarity", 0.8), ("rest", 0.2)), 0.1),
                    Projection("pause", (("clarity", 0.5), ("rest", 0.8)), 0.2), limit=0.3)


def choose(scene: Opportunity, index: int, *, deadline: bool) -> Observed:
    """Synthetic local policy sees the options, but no target, attitude, loss or projection."""
    field = "pages" if deadline else "break_minutes"
    chosen, other = sorted((scene.first, scene.second), key=lambda o: int(dict(o.facts)[field]), reverse=True)
    event = Episode(scene.study.scope, scene.event, day(index), ())
    act = Action(event, scene.study.observer, scene.recipient, scene.study.synthetic, chosen.aim)
    return Observed(Contrast(act, other.aim, scene.context, True, chosen.facts, other.facts), day(index + 1))


async def main() -> None:
    async with PREVIOUS["scenario"]() as scene:
        row = PREVIOUS["forecast"](scene.target)
        first, second = opportunity(row), opportunity(row, 61)
        work = choose(first.scene, 58, deadline=True)
        rest = choose(second.scene, 62, deadline=False)
        for plans, facts in (((first,), ()), ((first, second), (work, rest)),
                             ((replace(first, limit=0.15),), (work,)),
                             ((first,), (replace(work, case=replace(work.case, free=False)),))):
            result = await replay(scene.engine, scene.history, ticks=CLOCK, at=day(65),
                                  preferences=scene.preferences, comparisons=(scene.target.comparison,),
                                  outlooks=(row,), prospects=plans, observations=facts)
            for finding in result.findings:
                target = finding.formation.intention
                assert target is not None
                print(target.direction, finding.prospect.scene.event,
                      finding.fact.case.act.aim if finding.fact else "—", finding.result,
                      round(finding.gap, 3) if finding.gap is not None else "—",
                      "замечено расхождение", finding.notice is not None)


if __name__ == "__main__":
    asyncio.run(main())
