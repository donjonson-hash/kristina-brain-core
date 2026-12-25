"""Private synthetic comparisons. Run with python -m examples.motive_fairness."""

import asyncio
import json
from datetime import timedelta
from itertools import combinations

from examples import motive_attribution as previous
from kristina_brain.affect_shadow import Episode
from kristina_brain.motive_fairness import GOALS, VERSION, Standard, replay
from kristina_brain.preference_change import Position
from kristina_brain.self_appraisal import Action
from kristina_brain.self_inquiry import Tick
from kristina_brain.value_learning import Review, Tradeoff

SCENARIOS = ("fairness", "rest", "relief", "tie", "missing", "no_standard", "prompt", "no_revision", "withdrawn")
AIMS = {"fairness": "correct_private_judgment", "rest": "set_aside", "relief": "soothe_self"}
MINUTE = previous.MINUTE


def comparisons(topic, start, scenario):
    """Same earlier acts, different personal appraisals of the available alternatives."""
    pairs = list(combinations(GOALS, 2))
    if scenario == "missing":
        pairs.pop()
    if scenario == "tie":
        pairs += pairs
    order = {"rest": ("rest", "fairness", "relief"),
             "relief": ("relief", "rest", "fairness")}.get(scenario, GOALS)
    history = []
    for i, (left, right) in enumerate(pairs):
        when = start - timedelta(days=10 - i)
        event = Episode(topic.scope, f"private-{i}", when, ())
        action = Action(event, topic.observer, topic.recipient, True, AIMS[left])
        pair = Tradeoff(action, AIMS[right], left, right, True)
        chosen = right if i >= 3 or order.index(right) < order.index(left) else left
        at = when + MINUTE
        history.append(Review(pair, topic.observer, 1, f"preference-{i}", at, at, Position(frozenset({AIMS[chosen]}))))
    return history


def inputs(base, scenario):
    forecast, rows, claim, earlier, cut = base
    topic = forecast.topic
    start = rows[0].outcome.enacted.trace.decision.fact.source.occurred_at
    before = start - timedelta(days=2)
    standard = Standard(topic, topic.observer, "own-rule", before, before, True)
    moment = earlier[-1].at + MINUTE
    ticks = [*earlier, Tick(moment, "prompt" if scenario == "prompt" else "free"), Tick(moment + MINUTE, "free")]
    return dict(forecast=forecast, rows=rows, claim=claim, ticks=ticks, at=cut,
                standard=None if scenario == "no_standard" else standard,
                preferences=comparisons(topic, start, scenario))


async def demo():
    results = []
    for side in ("distance", "contact"):
        base = await previous.setup(side)
        for scenario in SCENARIOS:
            source = base
            if scenario in ("withdrawn", "no_revision"):
                source = await previous.setup(side, "withdrawn" if scenario == "withdrawn" else "request_only")
            result = replay(**inputs(source, scenario))
            weights = None
            if result.priorities and result.priorities.status == "estimated":
                weights = {p.goal: p.weight for p in result.priorities.perspective.priorities}
            results.append({
                "side": side, "scenario": scenario, "status": result.status,
                "qualified": result.attribution.revision is not None, "recognized": result.recognition is not None,
                "formed": result.formed is not None, "weights": weights,
            })
    return {"version": VERSION, "private": True, "synthetic": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
