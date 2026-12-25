"""SQLite synthetic histories with a held-out turn. Run with python -m examples.motive_learning."""

import asyncio
import json
from datetime import timedelta

from examples import chris_farewell as scene
from examples import motive_choice as choices
from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.affect_shadow import Episode
from kristina_brain.ambivalence import Pair, Report
from kristina_brain.cognitive_autonomy import Probe, Receipt
from kristina_brain.cognitive_input import load_fact
from kristina_brain.farewell_choice import form
from kristina_brain.motive_aftereffect import Reading, Trace
from kristina_brain.motive_learning import VERSION, Enactment, Outcome, decide
from kristina_brain.personal_value import Perspective, Priority
from kristina_brain.reappraisal import Mark
from kristina_brain.recovery import at_time
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading as Rating
from kristina_brain.self_appraisal import Activity

TOPIC = choices.previous.TOPIC
SERIES = {
    "empty": (),
    "unknown": (None, None),
    "negative": (-1, -1),
    "once": (1,),
    "positive": (1, 1),
    "improving": (-1, -1, 1, 1),
    "worsening": (1, 1, -1, -1),
    "interleaved": (1, -1, 1, -1),
}


async def turn(engine, clock, name, state, *, line="До встречи, Крис.", rating=None):
    scope, speaker, recipient = TOPIC.scope, TOPIC.observer, TOPIC.recipient
    await engine.ingest_message(scope_id=scope, event_id=name, user_input=line)
    source = MemorySource(source_id="src-" + name, observer_id=speaker, author_id=recipient, channel="observation",
                          event_id=name, kind="synthetic", occurred_at=clock.now_utc())
    await engine.record_memory_source(scope, source=source)
    fact = await load_fact(engine, scope=scope, source_id=source.source_id)
    note = MemoryInterpretation(source_id=source.source_id, source_revision=fact.revision,
                                interpretation_id="note-" + name, expected_version=0, zone="emotional",
                                meaning_id=TOPIC.name)
    clock.advance(minutes=1)
    await engine.interpret_memory(scope, interpretation=note)
    mark = Mark(scope, note, clock.now_utc(), rating or Rating(0, Ratings()), TOPIC.name)
    experience = await at_time(engine, scope=scope, observer=speaker, recipient=recipient,
                               source_id=source.source_id, at=clock.advance(minutes=1), marks=[mark], signals=[])
    assert experience is not None
    args = choices.inputs((fact, experience), state=state)
    return {key: args[key] for key in ("fact", "experience", "frame", "history", "feelings")}


async def series(side, *, count=4, scenes=None):
    """Past acts and a distinct test pair. Both past decisions are formed without a memory gain."""
    first, second = (scene.BASE, choices.QUIET) if side == "distance" else (choices.QUIET, scene.BASE)
    clock = FixedClock(scene.START)
    engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), clock=clock)
    await engine.start()
    acts = []
    try:
        for i in range(count + 1):
            before = await turn(engine, clock, f"{side}-old-{i}", first)
            d = form(**before, version=1).decision
            origin = before["frame"].step.episode
            report = Report(TOPIC, origin, choices.previous.INITIAL)
            trace = Trace(d, Reading(d.key, report, origin.at, True))
            assert trace.side == side
            clock.advance(hours=24)
            scene_data = scenes[i] if scenes is not None and i < count else {}
            args = await turn(engine, clock, f"{side}-new-{i}", first if i == count else second, **scene_data)
            event = args["frame"].step.episode
            fresh = Reading(d.key, Report(TOPIC, event, Pair(0.8, 0.8)), event.at, True)
            if i == count:
                return tuple(acts), dict(trace=trace, rows=[fresh], **args, first_version=1, present_gain=0.2)

            # Only the locally enacted branch receives a private assessment.
            choice = form(**args, version=1)
            probe = Probe(choice.decision)
            if choice.wish == "farewell":
                pending = probe.attempt(generator="fixture", render=scene.render_line(scene.BYE), assess=scene.annotate)
                probe.record(Receipt(ticket=pending.ticket, receipt_id=f"synthetic-{side}-{i}", delivered=True))
            act = Episode(TOPIC.scope, f"{side}-act-{i}", clock.advance(minutes=1), ())
            action = Activity(act, TOPIC.observer, TOPIC.recipient, True, choice.wish)
            acts.append(Enactment(trace, fresh, choice.decision.key, action, probe))
            clock.advance(hours=24)
    finally:
        await engine.shutdown()


def evaluate(enacted, value, *, version=1, known_at=None):
    act = enacted.action
    goals = (Priority("boundaries", 1, value, None, None),)
    view = Perspective(act, act.observer, version, f"basis-{act.event.event_id}-{version}",
                       known_at or act.event.at + timedelta(hours=version), goals, None)
    return Outcome(enacted, view)


async def demo():
    results = []
    for side in ("distance", "contact"):
        acts, args = await series(side)
        for i, (name, values) in enumerate(SERIES.items()):
            rows = [evaluate(acts[j], value) for j, value in enumerate(values)]
            result = decide(**dict(args, first_version=1 + i * 3), outcomes=rows)
            pair = result.contrast
            results.append({
                "side": side, "case": name, "past": values,
                "estimate": result.estimate, "applied": pair.memory_gain,
                "timeline": [[m.positive, m.negative] for m in result.timeline],
                "present": choices.describe(pair.present), "linked": choices.describe(pair.linked),
            })
    return {"version": VERSION, "synthetic": True, "private": True, "results": results}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), indent=2))
