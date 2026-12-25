"""Repeated private openings of one selected source, using simulated receipts and feelings."""

import asyncio
import json
from dataclasses import replace
from datetime import timedelta

from examples import motive_attribution, motive_episode_choice, motive_selectivity
from kristina_brain.motive_episode_choice import choose
from kristina_brain.motive_reexperience import VERSION, Visit, replay
from kristina_brain.self_inquiry import Tick

SCENARIOS = ("timeline", "reverse", "same", "ceiling", "zero", "partial", "pending", "unavailable", "withdrawn", "tie")
MINUTE = timedelta(minutes=1)


async def inputs(base, scenario):
    route = {"reverse": "warm", "tie": "tie"}.get(scenario, "wary")
    args = motive_episode_choice.inputs(base, route)
    choice = choose(**args).current
    if choice.selected is None or scenario == "pending":
        return dict(args, visits=[])
    levels = {
        "timeline": [(0.1, 0.9), (0.5, 0.5), (0.8, 0.1)],
        "reverse": [(0.9, 0.1), (0.5, 0.5), (0.1, 0.8)],
        "same": [(0.1, 0.9)] * 2,
        "ceiling": [(1.0, 0.8)],
        "partial": [(0.1, None)],
        "withdrawn": [(0.1, 0.9), (0.5, 0.5)],
    }.get(scenario, [(0.1, 0.9)])
    visits = []
    topic = args["forecast"].topic
    for index, pair in enumerate(levels, 1):
        at = choice.tick.at + MINUTE * (5 * index)
        state = motive_selectivity.feelings(topic, f"present-{index}", at - MINUTE, pair)
        request = Tick(at, "free")
        args["ticks"].append(request)
        opened = scenario != "unavailable"
        strength = 0.0 if scenario == "zero" else 0.8
        visits.append(Visit(choice, choice.selected, topic.observer, index, f"visit-{index}", state,
                            request, at + MINUTE, f"receipt-{index}" if opened else None, strength if opened else None))
    if scenario == "withdrawn":
        withdrawn = (await motive_attribution.setup(base[0].side, scenario="withdrawn"))[1][-1]
        changed = replace(withdrawn.outcome.assessment, known_at=visits[0].known_at + MINUTE)
        args["rows"] = [*args["rows"], replace(withdrawn, outcome=replace(withdrawn.outcome, assessment=changed))]
    return dict(args, visits=visits)


def describe(args, side, scenario):
    report = replay(**args)
    source = report.original

    def pair(p):
        return [p.first, p.second]

    return {
        "side": side, "scenario": scenario, "status": report.status,
        "selected": args["impressions"].index(source) + 1 if source else None,
        "original": pair(source.feelings.feelings()) if source else None,
        "versions": [dict(version=r.version, before=pair(r.before), strength=r.visit.strength,
                          after=pair(r.after), applied=pair(r.applied), residual=pair(r.residual))
                     for r in report.history],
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
