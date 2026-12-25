"""A synthetic extra inference in encounter 2, never a statement from a live agent."""

import asyncio
import json
from dataclasses import replace
from datetime import timedelta

from examples import motive_attribution, motive_past_meaning
from kristina_brain.forecast_evidence import Inference, Observation
from kristina_brain.motive_hindsight import VERSION, EvidenceItem, Judgment, Knowledge, inspect, proposition
from kristina_brain.motive_past_meaning import reassess
from kristina_brain.self_inquiry import Tick

SCENARIOS = ("early", "late", "forgot", "skill", "unknown", "simultaneous", "conflict", "inference",
             "tentative", "correct", "prompt", "withdrawn")
SECOND = timedelta(seconds=1)


async def inputs(base, scenario):
    args = await motive_past_meaning.inputs(base, "second")
    prior = reassess(**args)
    key = prior.current.reading.key
    start = prior.experience.original.feelings.episode.at
    moment = start + 60 * SECOND
    q = proposition(key)
    claim = Inference("private-inference", moment, moment, q, scenario != "correct")
    judgment = Judgment(key, key.speaker, claim, "tentative" if scenario == "tentative" else "certain")
    delay = {"late": 90, "simultaneous": 0}.get(scenario, -30)
    observation = Observation("direct-check", start, moment + delay * SECOND, q, False)
    evidence = [EvidenceItem(key, observation)]
    sources = (observation,) if delay < 0 else ()
    if scenario == "inference":
        sources = ()
        evidence = [EvidenceItem(key, Inference("another-guess", start, start, q, False))]
    if scenario == "conflict":
        evidence.append(EvidenceItem(key, replace(observation, positive=True, basis="other-check",
                                                  known_at=moment + SECOND)))
    checkpoint = None
    if scenario != "unknown":
        checkpoint = Knowledge(key, key.speaker, "prior-state", moment - SECOND, sources,
                               scenario != "forgot" if sources else None, scenario != "skill" if sources else None)
    tick = Tick(prior.current.tick.at + 30 * SECOND, "prompt" if scenario == "prompt" else "free")
    args["ticks"].append(tick)
    if scenario == "withdrawn":
        withdrawn = (await motive_attribution.setup(base[0].side, scenario="withdrawn"))[1][-1]
        assessment = replace(withdrawn.outcome.assessment, known_at=tick.at + SECOND)
        args["rows"] = [*args["rows"], replace(withdrawn, outcome=replace(withdrawn.outcome, assessment=assessment))]
    return dict(args, judgment=judgment, knowledge=checkpoint, evidence=evidence)


def describe(args, side, scenario):
    result = inspect(**args)
    audit = result.historical
    judgment = args["judgment"]
    state = audit.checkpoint if audit else None
    delay = None
    if audit and audit.observations:
        delay = (audit.observations[0].known_at - judgment.claim.at).total_seconds()
    meaning = audit.meaning if audit else reassess(**{k: v for k, v in args.items()
                                                    if k not in ("judgment", "knowledge", "evidence")}).current
    return {
        "side": side, "scenario": scenario, "status": result.status, "finding": audit.finding if audit else None,
        "claim": judgment.claim.positive, "confidence": judgment.confidence,
        "then": audit.then if audit else None, "now": audit.now if audit else None,
        "recalled": state.recalled if state else None, "understood": state.understood if state else None,
        "delay": delay, "meaning": meaning.value,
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
