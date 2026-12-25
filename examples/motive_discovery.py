"""Synthetic competing observations. No live messages, agents or remote models."""

import asyncio
import json
from dataclasses import replace
from datetime import timedelta

from examples import motive_confidence as prior
from kristina_brain.motive_confidence import freeze
from kristina_brain.motive_discovery import VERSION, discover
from kristina_brain.self_inquiry import Tick

MINUTE = timedelta(minutes=1)
SCENARIOS = ("energy", "topic", "meetings", "tie", "failed", "missing", "prompt", "withdrawn")


def setup(acts, scenario="energy"):
    # Topic finished, energy points, meetings in a trailing window, later assessment.
    contrast = {
        "topic": ((True, 70, 7, 1), (False, 30, 6, -1)),
        "meetings": ((False, 30, 7, 1), (True, 30, 3, -1)),
        "tie": ((True, 30, 7, 1), (False, 70, 3, -1)),
        "missing": ((False, None, 7, 1), (True, 70, 6, -1)),
    }.get(scenario, ((False, 30, 7, 1), (True, 70, 6, -1)))
    samples = [(False, 80, 2, -1), (True, 20, 8, 1), *contrast,
               (True, 35, 6, 1), (False, 65, 4, 1 if scenario == "failed" else -1)]
    rows = []
    for act, (finished, energy, meetings, value) in zip(acts, samples, strict=True):
        measurements = (("meetings", meetings),)
        if energy is not None:
            measurements += (("energy", energy),)
        rows.append(replace(prior.case(act, value), topic_finished=finished, measurements=measurements))
    original = freeze(prior.learning.TOPIC, acts[0].trace.side, prior.ROUTINE, rows,
                      at=rows[0].outcome.assessment.known_at + MINUTE)
    ticks = [Tick(r.outcome.assessment.known_at + MINUTE, "prompt" if scenario == "prompt" else "free")
             for r in rows[1:]]
    if scenario == "withdrawn":
        rows.append(replace(rows[-1], outcome=prior.learning.evaluate(acts[-1], None, version=2)))
    return original, rows, ticks


async def demo():
    results = []
    for side in ("distance", "contact"):
        acts, _ = await prior.learning.series(side, count=6)
        for scenario in SCENARIOS:
            original, rows, ticks = setup(acts, scenario)
            steps = []
            for row in rows:
                moment = row.outcome.assessment.known_at + 2 * MINUTE
                report = discover(original, rows, ticks=ticks, at=moment)
                current = report.current
                measurements = dict(row.measurements)
                steps.append({
                    "finished": row.topic_finished,
                    "energy": measurements.get("energy"),
                    "meetings": measurements["meetings"],
                    "value": row.outcome.assessment.priorities[0].past,
                    "phase": "superseded" if report.superseded else current.phase if current else "original",
                    "remaining": [r.name for r in current.remaining] if current else [],
                    "selected": current.selected.name if current and current.selected else None,
                    "checks": len(current.checks) if current else 0,
                })
            results.append({"side": side, "scenario": scenario, "steps": steps})
    return {"version": VERSION, "private": True, "synthetic": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
