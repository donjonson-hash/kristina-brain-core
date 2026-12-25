"""Synthetic intention after a selective memory sample. No search execution."""

import asyncio
import json
from dataclasses import replace
from datetime import timedelta

from examples import motive_attribution, motive_fairness, motive_selectivity
from kristina_brain.motive_recall_intent import VERSION, Estimate, form
from kristina_brain.motive_selectivity import examine
from kristina_brain.self_inquiry import Tick

SCENARIOS = ("wary", "warm", "rest", "limit", "capacity", "tie", "unknown", "prompt", "neutral_gap", "recent")


def inputs(base, scenario):
    args = motive_selectivity.inputs(base, scenario if scenario in ("warm", "recent") else "wary")
    if scenario == "rest":
        args["preferences"] = motive_fairness.inputs(base, "rest")["preferences"]
    if scenario == "neutral_gap":
        args["impressions"] = [replace(r, tone=0) if r.tone == 1 else r for r in args["impressions"]]
    audit = examine(**args).current
    when = audit.tick.at + timedelta(seconds=30)
    estimate = Estimate(audit, audit.state.topic.observer, "private-outlook", when, when,
                        chance=None if scenario == "unknown" else 0.9,
                        cost=1 / 15 if scenario == "tie" else 0.04,
                        capacity=0.02 if scenario == "capacity" else 0.8,
                        limit=0.02 if scenario == "limit" else 0.2)
    tick = Tick(when + timedelta(seconds=30), "prompt" if scenario == "prompt" else "free")
    return dict(args, ticks=[*args["ticks"], tick], estimate=estimate)


def describe(args, side, scenario):
    result = form(**args)
    f = result.current
    e = args["estimate"]
    audit = e.target
    ids = {r.key: i for i, r in enumerate(audit.history, 1)}
    return {
        "side": side, "scenario": scenario, "status": f.outcome if f else result.status,
        "tone": f.seek_tone if f else None, "inclined": f.inclined if f else None,
        "d0": float(audit.control.distance), "d1": float(audit.emotional.distance),
        "history": [r.tone for r in audit.history], "emotional": [ids[k] for k in audit.emotional.selected],
        "chance": e.chance, "cost": e.cost, "capacity": e.capacity, "limit": e.limit,
        "score": f.score if f else None, "alternative": f.alternative if f else None,
    }


async def demo():
    results = []
    for side in ("distance", "contact"):
        base = await motive_attribution.setup(side)
        results.extend(describe(inputs(base, name), side, name) for name in SCENARIOS)
    return {"version": VERSION, "synthetic": True, "private": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
