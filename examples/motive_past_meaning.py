"""Synthetic paired replays of an encounter's personal meaning. No message or agent access."""

import asyncio
import json
from datetime import timedelta

from examples import motive_attribution, motive_reexperience
from kristina_brain.affect_shadow import Episode
from kristina_brain.motive_past_meaning import GOALS, VERSION, Reading, reassess
from kristina_brain.motive_reexperience import replay
from kristina_brain.preference_change import Position
from kristina_brain.self_appraisal import Action
from kristina_brain.self_inquiry import Tick
from kristina_brain.value_learning import Review, Tradeoff

SCENARIOS = ("retain", "less", "balance", "reverse", "priorities", "different_state",
             "sequence", "unknown", "prompt", "unavailable", "withdrawn", "second")
SECOND = timedelta(seconds=1)
ORIGINAL, MIXED, NEGATIVE = (0.9, 0.6), (0.9, -0.6), (0.0, -0.6)


def comparison(source, favor_independence):
    key = source.key
    when = source.feelings.episode.at - timedelta(days=4)
    event = Episode(key.scope, "personal-choice", when, ())
    action = Action(event, key.speaker, key.recipient, True, "stay_together")
    tradeoff = Tradeoff(action, "set_own_schedule", *GOALS, True)
    chosen = tradeoff.alternative if favor_independence else action.aim
    return Review(tradeoff, key.speaker, 1, "personal-comparison", when + SECOND, when + SECOND,
                  Position(frozenset({chosen})))


async def inputs(base, scenario):
    route = {"different_state": "ceiling", "second": "reverse", "unavailable": "unavailable",
             "withdrawn": "withdrawn"}.get(scenario, "timeline")
    args = await motive_reexperience.inputs(base, route)
    if scenario not in ("sequence", "withdrawn"):
        args["visits"] = args["visits"][:1]
        args["ticks"] = [t for t in args["ticks"] if t.at <= args["visits"][0].request.at]
    timeline = replay(**args)
    source = timeline.original
    key = source.key
    when = source.known_at + SECOND
    initial = Reading(key, key.speaker, "original-meaning", when, when, *ORIGINAL)
    effects = {"retain": [ORIGINAL], "balance": [(0.3, -0.6)], "reverse": [NEGATIVE],
               "unknown": [(0.9, None)], "sequence": [MIXED, NEGATIVE, ORIGINAL]}.get(scenario, [MIXED])
    readings = []
    for i, response in enumerate(timeline.history):
        stamp = response.visit.known_at + 10 * SECOND
        readings.append(Reading(key, key.speaker, f"meaning-{i}", stamp, stamp, *effects[i], response))
        args["ticks"].append(Tick(stamp + 20 * SECOND, "prompt" if scenario == "prompt" else "free"))
    return dict(args, initial=initial, comparisons=[comparison(source, scenario == "priorities")], readings=readings)


def describe(args, side, scenario):
    record = reassess(**args)
    source = record.experience.original
    original = source.feelings.feelings()
    weights = {p.goal: p.weight for p in record.initial.perspective.priorities}

    def describe_value(item):
        return dict(effects=[item.reading.closeness, item.reading.self_direction], value=item.value)

    return {
        "side": side, "scenario": scenario, "status": record.status,
        "selected": args["impressions"].index(source) + 1,
        "original": [original.first, original.second], "weights": [weights[goal] for goal in GOALS],
        "initial": describe_value(record.initial),
        "versions": [dict(describe_value(m), version=m.perspective.version,
                          feelings=[m.reading.response.after.first, m.reading.response.after.second])
                     for m in record.revisions],
    }


async def demo():
    results = []
    for side in ("distance", "contact"):
        base = await motive_attribution.setup(side)
        for name in SCENARIOS:
            results.append(describe(await inputs(base, name), side, name))
    return {"version": VERSION, "synthetic": True, "private": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
