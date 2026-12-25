"""Synthetic private replay of a proposed correction, with independent checks."""

import asyncio
import json
from dataclasses import replace
from datetime import timedelta

from examples import motive_confidence as prior
from kristina_brain.motive_confidence import freeze
from kristina_brain.motive_reconsideration import VERSION, reconsider
from kristina_brain.self_inquiry import Tick

SCENARIOS = ("qualified", "failed", "one_condition", "unknown", "prompt", "supported", "reversed", "withdrawn")
MINUTE = timedelta(minutes=1)


def setup(acts, name="qualified"):
    side = acts[0].trace.side
    values = {
        "failed": (-1, 1, -1, -1),
        "supported": (-1, -1, -1, -1),
        "reversed": (1, -1, 1, -1),
    }.get(name, (-1, 1, -1, 1))
    flags = {
        "one_condition": (False, True, True, True),
        "unknown": (False, None, False, True),
    }.get(name, (False, True, False, True))
    if name == "one_condition":
        values = (-1, 1, 1, 1)
    rows = [replace(prior.case(act, value), topic_finished=flag)
            for act, value, flag in zip(acts, values, flags, strict=True)]
    forecast = freeze(prior.learning.TOPIC, side, prior.ROUTINE, rows[:1],
                      at=rows[0].outcome.assessment.known_at + MINUTE)
    ticks = [Tick(r.outcome.assessment.known_at + MINUTE, "prompt" if name == "prompt" else "free")
             for r in rows[1:]]
    if name == "withdrawn":
        rows.append(replace(prior.case(acts[-1], None, version=2), topic_finished=flags[-1]))
    return forecast, rows, ticks


async def demo():
    results = []
    for side in ("distance", "contact"):
        acts, args = await prior.learning.series(side)
        cut = args["fact"].source.occurred_at
        for name in SCENARIOS:
            original, rows, ticks = setup(acts, name)
            report = reconsider(original, rows, ticks=ticks, at=cut)
            steps = []
            for i, row in enumerate(rows):
                moment = row.outcome.assessment.known_at + 2 * MINUTE
                partial = reconsider(original, rows, ticks=ticks, at=moment)
                last = partial.current
                steps.append({
                    "event": row.outcome.enacted.action.event.event_id,
                    "assessment_version": row.outcome.assessment.version,
                    "value": row.outcome.assessment.priorities[0].past,
                    "finished": row.topic_finished,
                    "trigger": ticks[i - 1].trigger if 1 <= i <= len(ticks) else None,
                    "status": "superseded" if partial.superseded else last.finding if last else "original",
                    "revision": last.version if last else None if partial.superseded else 1,
                    "positive_when_finished": last.alternative.positive_when_finished
                    if last and last.alternative else None,
                })
            results.append({
                "side": side, "scenario": name, "original": original.positive, "steps": steps,
                "revisions": [{"version": r.version, "parent": r.parent, "finding": r.finding,
                               "evidence": [x.outcome.assessment.basis for x in r.basis],
                               "checks": [t.group.origin for t in r.trials]} for r in report.revisions],
                "superseded": report.superseded,
            })
    return {"version": VERSION, "private": True, "synthetic": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
