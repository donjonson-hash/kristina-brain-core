"""Synthetic episode choice. Run with python -m examples.motive_episode_choice."""

import asyncio
import json
from dataclasses import replace
from datetime import timedelta

from examples import motive_attribution, motive_recall_intent
from kristina_brain.motive_episode_choice import VERSION, Importance, Outlook, Prospect, choose
from kristina_brain.motive_recall_intent import form
from kristina_brain.self_inquiry import Tick

SCENARIOS = ("wary", "warm", "importance", "chance", "cost", "limit", "capacity", "defer",
             "tie", "unknown", "no_gain", "prompt", "rest")
# Adjacent pleasant and unpleasant encounters share parameters for the symmetry control.
PROFILES = ((0.90, 0.80, 0.10), (0.80, 0.80, 0.08), (0.75, 0.72, 0.06),
            (0.65, 0.70, 0.07), (0.60, 0.75, 0.09))


def inputs(base, scenario):
    args = motive_recall_intent.inputs(base, scenario if scenario in ("warm", "rest") else "wary")
    if scenario in ("limit", "capacity", "defer"):
        params = {"limit": {"limit": 0.08}, "capacity": {"capacity": 0.05}, "defer": {"limit": 0.05}}
        args["estimate"] = replace(args["estimate"], **params[scenario])
    return with_forecast(args, scenario)


def with_forecast(args, scenario):
    intent = form(**args).current
    audit = intent.estimate.target
    when = intent.tick.at + timedelta(seconds=30)
    tick = Tick(when + timedelta(seconds=30), "prompt" if scenario == "prompt" else "free")
    prospects = []
    for i, row in enumerate(audit.history):
        if row.tone != intent.seek_tone or row.key in audit.emotional.selected:
            continue
        value, chance, cost = PROFILES[i // 2]
        if i == 0:
            if scenario == "importance":
                value = 0.70
            if scenario == "chance":
                chance = 0.60
            if scenario in ("cost", "tie"):
                cost = 0.18 if scenario == "cost" else 0.16
        if scenario == "unknown" and i == 0:
            chance = None
        if scenario == "no_gain":
            chance = 0.05
        mark = Importance(row.key, row.key.speaker, f"importance-{i}", row.known_at + timedelta(seconds=1), value)
        prospects.append(Prospect(mark, chance, cost))
    outlook = None
    if intent.outcome == "seek":
        outlook = Outlook(intent, audit.state.topic.observer, "episode-costs", when, when, tuple(prospects))
    return dict(args, ticks=[*args["ticks"], tick], outlook=outlook)


def describe(args, side, scenario):
    result = choose(**args)
    current = result.current
    estimate = args["estimate"]
    audit = estimate.target
    ids = {row.key: i for i, row in enumerate(audit.history, 1)}
    return {
        "side": side, "scenario": scenario, "status": current.outcome if current else result.status,
        "tone": args["outlook"].target.seek_tone if args["outlook"] else None,
        "history": [r.tone for r in audit.history], "emotional": [ids[k] for k in audit.emotional.selected],
        "limit": estimate.limit, "capacity": estimate.capacity,
        "selected": ids[current.selected] if current and current.selected else None,
        "candidates": [
            {"id": ids[r.prospect.importance.key], "importance": r.prospect.importance.value,
             "chance": r.prospect.chance, "cost": r.prospect.cost,
             "score": r.score, "eligible": r.eligible}
            for r in current.evaluations
        ] if current else [],
    }


async def demo():
    results = []
    for side in ("distance", "contact"):
        base = await motive_attribution.setup(side)
        results.extend(describe(inputs(base, name), side, name) for name in SCENARIOS)
    return {"version": VERSION, "synthetic": True, "private": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
