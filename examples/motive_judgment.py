"""A future private question on the same history with and without one attention route."""

import asyncio
import json
from datetime import timedelta

from examples import motive_attribution, motive_fairness
from kristina_brain.motive_fairness import replay
from kristina_brain.motive_judgment import VERSION, Question, compare
from kristina_brain.self_inquiry import Tick

SCENARIOS = ("high", "low", "rest", "broad", "limited", "missing", "equal", "prompt", "withdrawn")


def inputs(base, scenario):
    args = motive_fairness.inputs(base, "rest" if scenario == "rest" else "fairness")
    earlier = args["ticks"]
    opened = earlier[-1].at + timedelta(hours=12)
    unavailable = (args["rows"][8].outcome.enacted.decision.key,) if scenario == "missing" else ()
    question = Question(
        args["forecast"].topic, args["claim"], opened, 20 if scenario == "low" else 80,
        "context" if scenario == "broad" else "episode", alone=True, new_contact=False, reward_expected=False,
        limit=4 if scenario == "limited" else 5, unavailable=unavailable,
    )
    tick = Tick(opened + motive_fairness.MINUTE, "prompt" if scenario == "prompt" else "free")
    return dict(args, question=question, ticks=[*earlier, tick, Tick(tick.at + motive_fairness.MINUTE, "free")])


def branch(question, run):
    anchor = question.original.key
    cells = {(r.energy, r.repeated): r.burden for r in run.recalled if r.key != anchor}
    return {
        "count": len(run.recalled),
        "anchor": any(r.key == anchor for r in run.recalled),
        "cells": [cells.get((level, repeated)) for level in (20, 80) for repeated in (False, True)],
        "delta": run.judgment.delta if run.judgment else None,
    }


async def demo():
    results = []
    for side in ("distance", "contact"):
        base = await motive_attribution.setup(side)
        for name in SCENARIOS:
            source = base
            if name in ("equal", "withdrawn"):
                source = await motive_attribution.setup(side, "energy_only" if name == "equal" else "withdrawn")
            args = inputs(source, name)
            report = compare(**args)
            question = args["question"]
            pair = report.current
            prior = pair.prior if pair else replay(**{k: v for k, v in args.items() if k != "question"})
            results.append({
                "side": side, "scenario": name, "status": report.status,
                "wish": prior.current is not None, "energy": question.energy,
                "control": branch(question, pair.control) if pair else None,
                "informed": branch(question, pair.informed) if pair else None,
            })
    return {"version": VERSION, "private": True, "synthetic": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
