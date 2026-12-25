"""Forecast the sign of a later personal appraisal. No public actions or live data."""

import asyncio
import json
from dataclasses import replace
from datetime import timedelta

from examples import motive_learning as learning
from kristina_brain.motive_confidence import VERSION, Case, assess, freeze

GAP = timedelta(microseconds=1)
ROUTINE = "ordinary"
SCENARIOS = {
    "confirmation": (-1, -1, -1, -1),
    "counterexample": (-1, -1, -1, 1),
    "exception": (-1, -1, -1, 1),
    "shared_origin": (-1, -1, -1, 1),
    "unknown": (-1, -1, -1, None),
    "positive": (1, 1, 1, -1),
}


def case(act, value, **kwargs):
    return Case(learning.evaluate(act, value, **kwargs), ROUTINE, act.action.event.event_id,
                act.decision.fact.source.occurred_at)


def scenario(acts, name):
    rows = [case(act, v) for act, v in zip(acts, SCENARIOS[name], strict=True)]
    if name == "exception":
        rows[-1] = replace(rows[-1], context="exceptional")
    if name == "shared_origin":
        rows[2] = replace(rows[2], origin=rows[1].origin)
    return rows


async def demo():
    results = []
    for side in ("distance", "contact"):
        acts, args = await learning.series(side)
        for i, name in enumerate(SCENARIOS):
            rows = scenario(acts, name)
            when = rows[0].outcome.assessment.known_at + GAP
            forecast = freeze(learning.TOPIC, side, ROUTINE, rows[:1], at=when)
            steps = []
            for row in rows:
                audit = assess(forecast, rows, at=row.outcome.assessment.known_at + 2 * GAP)
                steps.append({
                    "value": row.outcome.assessment.priorities[0].past,
                    "context": row.context, "origin": row.origin, "status": audit.finding,
                    "supported": audit.supporting, "opposed": audit.opposing, "conflicting": audit.conflicting,
                    "confidence": audit.confidence,
                })
            # Original policy consumes the same assessments, without a confidence multiplier.
            base = learning.decide(**dict(args, first_version=3 * i + 1), outcomes=[r.outcome for r in rows])
            results.append({"side": side, "scenario": name, "forecast_positive": forecast.positive,
                            "steps": steps, "memory_gain": base.estimate,
                            "decision": base.contrast.linked.decision.intent.choice})
    return {"version": VERSION, "synthetic": True, "private": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
