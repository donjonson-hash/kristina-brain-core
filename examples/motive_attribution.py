"""Separate the prediction of an appraisal from the burden of the encounter."""

import asyncio
import json
from dataclasses import replace

from examples import motive_discovery as discovery
from kristina_brain.motive_attribution import VERSION, ExclusiveClaim, review
from kristina_brain.motive_confidence import Encounter, freeze
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading
from kristina_brain.self_inquiry import Tick

prior = discovery.prior
MINUTE = discovery.MINUTE
MATRIX = {
    "both": (5, 8, 2, 5),
    "energy_only": (7, 7, 3, 3),
    "request_only": (2, 7, 2, 7),
    "opposite": (5, 6, 2, 8),
    "missing": (5, 8, None, 5),
}
SCENARIOS = (*MATRIX, "open", "prompt", "withdrawn")
REPEATED = (True, False, False, True, True, False, False, True, False, True)


async def setup(side="distance", scenario="both"):
    cells = MATRIX.get(scenario, MATRIX["both"])
    scenes = []
    for repeated, burden in zip(REPEATED, (8, 3, 4, 5, 4, 3, *cells), strict=True):
        prompt = "Крис, останься ещё на минуту."
        scenes.append({
            "line": (prompt + " " if repeated else "") + prompt,
            "rating": Reading(burden, Ratings(4, 7, 2)),
        })
    acts, args = await prior.learning.series(side, count=10, scenes=scenes)
    _, initial, ticks = discovery.setup(acts[:6])
    rows = []
    for i, act in enumerate(acts):
        # Mirror the synthetic energy scale to put the target on the low side.
        # The four new emotional readings carry no vote on the choice's value.
        row = initial[i] if i < 6 else prior.case(act, None)
        values = dict(row.measurements)
        values["energy"] = 100 - values["energy"] if i < 6 else (20 if i < 8 else 80)
        encounter = Encounter(act.decision.fact.source.occurred_at - MINUTE, REPEATED[i])
        rows.append(replace(row, measurements=tuple(values.items()), encounter=encounter))
    forecast = freeze(prior.learning.TOPIC, side, prior.ROUTINE, rows, at=rows[0].outcome.assessment.known_at + MINUTE)
    key = acts[0].decision.key
    claim = None if scenario == "open" else ExclusiveClaim(key, key.speaker, acts[0].action.event.at + MINUTE,
                                                          "own-explanation-1")
    moment = rows[-1].outcome.assessment.known_at + MINUTE
    ticks.append(Tick(moment, "prompt" if scenario == "prompt" else "free"))
    ticks.append(Tick(moment + MINUTE, "free"))
    if scenario == "withdrawn":
        withdrawn = prior.learning.evaluate(acts[5], None, version=2, known_at=moment + 3 * MINUTE)
        rows.append(replace(rows[5], outcome=withdrawn))
    return forecast, rows, claim, ticks, args["fact"].source.occurred_at


async def demo():
    results = []
    for side in ("distance", "contact"):
        for name in SCENARIOS:
            forecast, rows, claim, ticks, cut = await setup(side, name)
            report = review(forecast, rows, claim=claim, ticks=ticks, at=cut)
            panel = report.panel
            results.append({
                "side": side, "scenario": name, "status": report.status,
                "cells": [r.outcome.enacted.decision.experience.view.burden for r in rows[6:10]],
                "energy_delta": panel.energy_delta if panel else None,
                "repeat_delta": panel.repeat_delta if panel else None,
                "revised": report.revision is not None,
            })
    return {"version": VERSION, "private": True, "synthetic": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
