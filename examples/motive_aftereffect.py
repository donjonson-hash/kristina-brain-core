"""Run from the repository root with python -m examples.motive_aftereffect."""

import asyncio
import json
from datetime import timedelta

from examples import chris_farewell as scene
from kristina_brain.affect_shadow import Episode
from kristina_brain.ambivalence import Pair, Report, Topic
from kristina_brain.motive_aftereffect import VERSION, Reading, Trace, review

TOPIC = Topic("scene", "chris", "alex", "parting")
INITIAL = Pair(0.85, 0.65)


async def cases():
    fact, experience = await scene.observation()
    before = Report(TOPIC, Episode("scene", "bye", scene.START, ()), INITIAL)
    known_at = scene.START + timedelta(minutes=3)
    history = scene.history()
    overload = dict(scene.BASE, energy=0.1, anxiety=1.0, irritation=1.0)
    runs = (
        scene.decide(fact, experience, history),
        scene.decide(fact, experience, history, state=overload, version=2),
        scene.decide(fact, experience, scene.history(fulfilled=False), version=3),
    )
    # Same private measurements in all three controls. Only the core selects a response.
    return tuple(Trace(run.decision, Reading(run.decision.key, before, known_at, True)) for run in runs)


def sample(trace, name, hours, contact=None, distance=None):
    at = trace.decision.experience.view.at + timedelta(hours=hours)
    report = Report(TOPIC, Episode("scene", name, at, ()), Pair(contact, distance))
    return Reading(trace.decision.key, report, at, True)


def measurements(trace):
    return (
        sample(trace, "later", 1, 0.72, 0.55),
        sample(trace, "partial", 2, 0.60),
        sample(trace, "stronger", 3, 0.4, 0.8),
        sample(trace, "explicit_zero", 4, 0.35, 0.0),
        sample(trace, "again", 5, 0.3, 0.45),
    )


async def demo():
    results = []
    for trace in await cases():
        t = trace.decision.experience.view.at
        data = measurements(trace)
        rows = []
        for hours in (0, 1, 2, 3, 4, 5, 30 * 24):
            snapshot = review(trace, data, at=t + timedelta(hours=hours))
            now, stored = snapshot.current, snapshot.last_measured
            rows.append({
                "hours": hours,
                "current": now.value if now else None,
                "status": now.status if now else None,
                "last_followup": stored.reading.report.episode.event_id if stored else None,
                "change_from_origin": round(now.change_from_origin, 6) if now else None,
            })
        results.append({
            "decision_version": trace.decision.version,
            "choice": trace.decision.intent.choice,
            "side": trace.side,
            "origin": trace.origin,
            "initial": trace.initial,
            "rows": rows,
        })
    return {"version": VERSION, "synthetic": True, "private": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
