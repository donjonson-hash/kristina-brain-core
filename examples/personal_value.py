"""Synthetic controls for stage 4. Run from an editable checkout, no live agents."""
from __future__ import annotations

import asyncio
import runpy
from datetime import timedelta
from pathlib import Path

from kristina_brain import AI_COMPANION_PACK
from kristina_brain.affect_shadow import Assessment, Episode
from kristina_brain.personal_value import Perspective, Priority, Reflection, reflect
from kristina_brain.self_appraisal import Action, Activity, Fulfilment, Observation

SCENE = runpy.run_path(str(Path(__file__).with_name("chris_farewell.py")))
BASE, CUT = SCENE["BASE"], SCENE["START"]
START = CUT - timedelta(days=1)
STATEMENT = Action(Episode("hearing", "statement", START, ()), "kristina", "investigator", True, "testify")
WALK = Activity(Episode("scene", "walk", START, ()), "chris", "alex", True, "plan_route")
KEPT = Fulfilment(WALK, START + timedelta(hours=1), True)


def testimony(cost: float, *, truth_weight: float = 0.75) -> Reflection:
    # Priorities belong to this fictional scenario only. No moral ordering is built into reflect().
    feeling = Assessment("concern", 1.0, "kristina", cause="statement", focus="investigator")
    event = Episode("hearing", "after", START, (feeling,))
    priorities = (Priority("truth", truth_weight, 1.0, 1.0, 0.8),
                  Priority("safety", 1 - truth_weight, -0.6, -0.6, 0.2))
    stance = Perspective(STATEMENT, "kristina", 1, "reflection", START + timedelta(hours=1), priorities, cost)
    return reflect(STATEMENT, [Observation(STATEMENT, event, START)], [stance], at=CUT,
                   initial=BASE, baseline=BASE, profile=AI_COMPANION_PACK)


def walk(*, change: bool, alex: str = "warmth") -> Reflection:
    rows = SCENE["reactions"](WALK, "warmth", alex=alex)
    first = Perspective(WALK, "chris", 1, "shared_time", START + timedelta(hours=1),
                        (Priority("friendship", 0.4, 1, 1, 0.7), Priority("own_time", 0.6, 0.5, 0.5, 0.7)), 0.2)
    history = [first]
    if change:
        history.append(Perspective(WALK, "chris", 2, "missed_project", START + timedelta(hours=8),
                                   (Priority("friendship", 0.4, 1, 0.5, 0.7),
                                    Priority("own_time", 0.6, -1, -1, 0.7)), 0.2))
    return reflect(WALK, rows, history, at=CUT, initial=BASE, baseline=BASE, profile=AI_COMPANION_PACK)


async def main() -> None:
    fact, experience = await SCENE["observation"]()
    cases = {"testimony_low_cost": testimony(0.35), "testimony_high_cost": testimony(0.70),
             "testimony_safety_first": testimony(0.35, truth_weight=0.25),
             "walk_initial": walk(change=False), "walk_revised": walk(change=True)}
    for version, (name, report) in enumerate(cases.items(), start=1):
        print(name, "affect", report.valence.score, "value", report.personal_value, "future", report.future_value,
              "limit", report.cost_limit, "repeat", report.would_repeat, report.reason)
        if report.action == WALK:
            row = report.farewell_experience(KEPT)
            assert row is not None
            choice = SCENE["decide"](fact, experience, [row], version=version)
            route = next(s for s in choice.scores if s.aim == "plan_route")
            print("   preference", route.preference, "forecast", route.forecast, "wish", choice.wish)


if __name__ == "__main__":
    asyncio.run(main())
