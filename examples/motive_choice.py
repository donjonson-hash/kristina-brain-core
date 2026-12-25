"""Three versions of the same synthetic next turn. Run with python -m examples.motive_choice."""

import asyncio
import json
from datetime import timedelta
from itertools import product

from examples import chris_farewell as scene
from examples import motive_aftereffect as previous
from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation
from kristina_brain.affect_contour import Step, replay
from kristina_brain.affect_shadow import Episode
from kristina_brain.ambivalence import Report
from kristina_brain.cognitive_input import load_fact
from kristina_brain.farewell_choice import Experience
from kristina_brain.motive_aftereffect import Reading as Measurement
from kristina_brain.motive_aftereffect import Trace
from kristina_brain.motive_choice import VERSION, compare
from kristina_brain.reappraisal import Mark
from kristina_brain.recovery import at_time
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading

EVENT = "next-bye"
QUIET = dict(scene.BASE, anxiety=0.44, irritation=0.19, loneliness=0.23, energy=0.7)
GAINS = (0.0, 0.25, 0.5, 0.75, 1.0)


def fixed_history():
    # Separate synthetic cohort. Equal priors for a plain farewell and a deliberate pause.
    rows = []
    for i, aim in enumerate(("farewell", "pause", "plan_route", "write_first")):
        for j in range(4):
            when = scene.START - timedelta(days=16 - 4 * i - j)
            event = Episode("scene", f"matched-{i}-{j}", when, ())
            rows.append(Experience(event, "chris", "alex", True, when + timedelta(hours=1),
                                   aim, aim in ("farewell", "pause")))
    return tuple(rows)


HISTORY = fixed_history()


async def origins():
    fact, experience = await scene.observation()
    report = Report(previous.TOPIC, Episode("scene", "bye", scene.START, ()), previous.INITIAL)
    states = (scene.BASE, QUIET, dict(scene.BASE, anxiety=0.66))
    traces = []
    for version, state in enumerate(states, start=1):
        prior = scene.decide(fact, experience, HISTORY, state=state, version=version)
        reading = Measurement(prior.decision.key, report, scene.START + timedelta(minutes=3), True)
        traces.append(Trace(prior.decision, reading))
    return tuple(traces)


async def next_turn(origin):
    """Rebuild the initial synthetic source, then register a distinct next-day source."""
    old = origin.decision.fact
    clock = FixedClock(old.source.occurred_at)
    engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=clock)
    await engine.start()
    try:
        await engine.ingest_message(scope_id=old.scope, event_id=old.source.event_id, user_input="До встречи, Крис.")
        await engine.record_memory_source(old.scope, source=old.source)
        assert await load_fact(engine, scope=old.scope, source_id=old.source.source_id) == old
        next_at = origin.decision.experience.view.at + timedelta(hours=24)
        clock.advance(seconds=(next_at - clock.now_utc()).total_seconds())
        await engine.ingest_message(scope_id=old.scope, event_id=EVENT, user_input="До встречи, Крис.")
        source = old.source.model_copy(update=dict(source_id="next-turn", event_id=EVENT, occurred_at=clock.now_utc()))
        await engine.record_memory_source(old.scope, source=source)
        fact = await load_fact(engine, scope=old.scope, source_id=source.source_id)
        clock.advance(minutes=1)
        note = MemoryInterpretation(source_id=source.source_id, source_revision=fact.revision,
                                    interpretation_id="next-rating", expected_version=0, zone="emotional",
                                    meaning_id="parting")
        await engine.interpret_memory(old.scope, interpretation=note)
        mark = Mark(old.scope, note, clock.now_utc(), Reading(0, Ratings()), "parting")
        experience = await at_time(engine, scope=old.scope, observer=source.observer_id, recipient=source.author_id,
                                   source_id=source.source_id, at=clock.advance(minutes=1), marks=[mark], signals=[])
        assert experience is not None
        return fact, experience
    finally:
        await engine.shutdown()


def inputs(turn, *, state=scene.BASE):
    fact, experience = turn
    source = fact.source
    event = Episode(fact.scope, source.event_id, source.occurred_at, ())
    frame, = replay([Step(event, 0)], scope=fact.scope, observer=source.observer_id, recipient=source.author_id,
                    start=event.at, initial=state, baseline=state, profile=scene.AI_COMPANION_PACK)
    return dict(fact=fact, experience=experience, frame=frame, history=HISTORY,
                feelings=frozenset(), first_version=1, present_gain=0.2, memory_gain=0.75)


def describe(case):
    return {
        "choice": case.decision.intent.choice,
        "reason": case.reason,
        "strength": {s.aim: round(s.strength, 6) for s in case.scores},
    }


async def demo():
    traces = await origins()
    turn = await next_turn(traces[0])
    results = []
    version = 1
    states = {"base": scene.BASE, "quiet": QUIET}
    for (name, state), trace in product(states.items(), traces):
        row = previous.sample(trace, EVENT, 24, contact=0.8, distance=0.8)
        args = inputs(turn, state=state)
        for gain in GAINS:
            args.update(first_version=version, memory_gain=gain)
            pair = compare(trace, [row], **args)
            results.append({
                "state": name,
                "original_choice": trace.decision.intent.choice,
                "side": trace.side,
                "gain": gain,
                "first_version": version,
                "reinforcement": round(pair.reinforcement, 6),
                "baseline": describe(pair.baseline),
                "present": describe(pair.present),
                "linked": describe(pair.linked),
                "changed": pair.changed,
            })
            version += 3
    return {"version": VERSION, "synthetic": True, "private": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
