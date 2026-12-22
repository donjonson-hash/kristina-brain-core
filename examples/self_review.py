"""Paired synthetic continuations. No assessment, stance or predicted winner is supplied."""
from __future__ import annotations

import runpy
from datetime import timedelta
from pathlib import Path

from kristina_brain.affect_shadow import Episode
from kristina_brain.self_appraisal import Action
from kristina_brain.self_inquiry import Tick
from kristina_brain.self_review import Finding, Forecast, Observed, Opportunity, Option, predict, review
from kristina_brain.value_discovery import Comparison, Contrast

CONTROL = runpy.run_path(str(Path(__file__).with_name("self_hypothesis.py")))
OWNER, day, option = CONTROL["OWNER"], CONTROL["day"], CONTROL["option"]
BASE: tuple[Comparison, ...] = CONTROL["CONTROL"]["history"]()
CLOCK: tuple[Tick, ...] = CONTROL["CONTROL"]["ticks"]() + tuple(
    Tick(day(i) + timedelta(minutes=30), "free") for i in (40, 45, 50)
)


def opportunities() -> tuple[Opportunity, ...]:
    return tuple(
        Opportunity(OWNER, f"event-{i}", "visitor", context, day(i - 1),
                    Option("a", option(host, minutes, people)), Option("b", option("kristina", minutes, people)))
        for i, context, host, minutes, people in (
            (40, "studio", "host", 30, 1),
            (45, "trip", "guide", 60, 3),
            (50, "gallery", "curator", 20, 2),
        )
    )


def freeze(scene: Opportunity, history: tuple[Comparison, ...]) -> Forecast:
    prediction = predict(scene, history, ticks=CLOCK)
    if prediction is None:
        raise ValueError("expected one reproducible candidate")
    return prediction


def observe(scene: Opportunity, index: int, *, own: bool) -> Observed:
    selected, other = (scene.second, scene.first) if own else (scene.first, scene.second)
    event = Episode(scene.study.scope, scene.event, day(index), ())
    action = Action(event, scene.study.observer, scene.recipient, scene.study.synthetic, selected.aim)
    case = Contrast(action, other.aim, scene.context, True, selected.facts, other.facts)
    return Observed(case, event.at)


def experiment(*, own_trip: bool = False, own_gallery: bool = False) -> tuple[Finding, ...]:
    # Each forecast is calculated before the corresponding outcome is added.
    studio, trip, gallery = opportunities()
    first = freeze(studio, BASE)
    rows: tuple[Comparison, ...] = CONTROL["history"]()
    second = freeze(trip, rows[:-1])
    if own_trip:
        # End this branch before any retrospective preference for the changed trip.
        rows = rows[:-1]
        return review(OWNER, rows, ticks=CLOCK, forecasts=(first, second),
                      observations=(Observed(rows[-1].case, day(40)), observe(trip, 45, own=True)), at=day(46))
    third = freeze(gallery, rows)
    facts = [Observed(row.case, row.case.act.event.at) for row in rows[-2:]]
    facts.append(observe(gallery, 50, own=own_gallery))
    return review(OWNER, rows, ticks=CLOCK, forecasts=(first, second, third), observations=facts, at=day(51))


if __name__ == "__main__":
    for own_trip, own_gallery in ((False, False), (False, True), (True, False)):
        print("Время в поездке назначает", "Кристина" if own_trip else "гид")
        if not own_trip:
            print("Время в галерее назначает", "Кристина" if own_gallery else "куратор")
        for result in experiment(own_trip=own_trip, own_gallery=own_gallery):
            print(result.forecast.scene.context, "расхождение", result.mismatch,
                  "вопрос", result.question is not None, "вывод по паре", result.current)
