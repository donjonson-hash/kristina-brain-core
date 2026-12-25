"""Synthetic private replay. Historical feelings and evaluations use distinct fields."""

import asyncio
import json
from datetime import timedelta

from examples import motive_attribution, motive_judgment
from kristina_brain.affect_shadow import Assessment, Episode
from kristina_brain.ambivalence import Report
from kristina_brain.motive_selectivity import VERSION, Impression, examine
from kristina_brain.self_inquiry import Tick

SCENARIOS = ("wary", "warm", "both", "neutral", "negative_history", "recent", "full", "missing", "prompt", "reordered")
WARM, WARY, QUIET = (0.9, 0.1), (0.1, 0.9), (0.1, 0.1)


def feelings(topic, event_id, at, levels):
    parts = tuple(Assessment(name, level, topic.observer, focus=topic.recipient, cause=topic.cause)
                  for name, level in zip(("warmth", "wariness"), levels, strict=True))
    return Report(topic, Episode(topic.scope, event_id, at, parts))


def inputs(base, scenario):
    args = motive_judgment.inputs(base, "high")
    topic = args["forecast"].topic
    clock = args["ticks"]
    levels = {"warm": WARM, "recent": WARM, "both": (0.9, 0.9), "neutral": QUIET}.get(scenario, WARY)
    state = feelings(topic, "current-private-state", clock[-2].at + timedelta(seconds=30), levels)
    if scenario == "prompt":
        clock[-1] = Tick(clock[-1].at, "prompt")
        clock.append(Tick(clock[-1].at + timedelta(minutes=1), "free"))
    tones = [1, -1] * 5
    tags = [WARM, WARY] * 5
    if scenario == "negative_history":
        tones = [1, -1, 1] + [-1] * 7
        tags = [WARM, WARY, WARM] + [WARY] * 7
    elif scenario == "recent":
        tones = [1] * 5 + [-1] * 5
        tags = [QUIET] * 3 + [WARM] * 2 + [WARY] * 5
    elif scenario == "reordered":
        # Matching an emotional tag need not mean the encounter was judged unpleasant.
        tags = [WARY] * 4 + [WARM] * 6
    elif scenario == "missing":
        tones[0] = None
    impressions = []
    for i, (row, tag, tone) in enumerate(zip(args["rows"][:10], tags, tones, strict=True)):
        decision = row.outcome.enacted.decision
        prior = feelings(topic, decision.key.event_id, decision.fact.source.occurred_at, tag)
        impressions.append(Impression(decision.key, prior, f"impression-{i}", row.outcome.assessment.known_at, tone))
    return dict(args, impressions=impressions, state=state, limit=10 if scenario == "full" else 4)


def describe(args, side, scenario):
    result = examine(**args)
    audit = result.current
    tags = args["impressions"]
    ids = {r.key: i for i, r in enumerate(tags, 1)}
    mood = args["state"].feelings()
    return {
        "side": side, "scenario": scenario, "status": audit.finding if audit else result.status,
        "warmth": mood.first, "wariness": mood.second, "limit": args["limit"],
        "history": [r.tone for r in tags],
        "control": [ids[k] for k in audit.control.selected] if audit else None,
        "emotional": [ids[k] for k in audit.emotional.selected] if audit else None,
        "d0": float(audit.control.distance) if audit else None,
        "d1": float(audit.emotional.distance) if audit else None,
        "doubt": bool(audit and audit.doubt),
    }


async def demo():
    results = []
    for side in ("distance", "contact"):
        base = await motive_attribution.setup(side)
        results.extend(describe(inputs(base, name), side, name) for name in SCENARIOS)
    return {"version": VERSION, "synthetic": True, "private": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
