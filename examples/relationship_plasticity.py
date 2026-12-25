"""Synthetic matched histories on SQLite. Run python -m examples.relationship_plasticity."""

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.affect_circuit import Stimulus
from kristina_brain.affect_contour import Step
from kristina_brain.affect_shadow import Assessment, Episode
from kristina_brain.reappraisal import Mark
from kristina_brain.recall_agents import Catalog, Link, Original, Reference, Request, Thread
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading
from kristina_brain.relationship_plasticity import Rating, compare

NOW = datetime(2026, 1, 10, 12, tzinfo=UTC)
PAIR = Thread(scope="story", observer="a", recipient="b")
TOPIC = "support"
BASE = dict(
    energy=0.63, happiness=0.52, curiosity=0.59, anxiety=0.31, loneliness=0.30, creativity=0.58, irritation=0.13
)
PHRASE = "Хочешь, я побуду рядом?"


@asynccontextmanager
async def session(path):
    clock = FixedClock(NOW)
    engine = BrainEngine(AsyncSQLiteStateStore(path), clock=clock)
    await engine.start()
    try:
        yield engine, clock
    finally:
        await engine.shutdown()


async def add(engine, clock, number, trust, *, kind="confirmed", topic=TOPIC, readiness=None):
    when = NOW - timedelta(days=7) + timedelta(hours=number)
    clock.set_utc(when)
    event, sid = f"e{number}", f"s{number}"
    # The trust reading is supplied separately. No automatic inference from the words.
    text = "Предложенная помощь оказана." if trust > 5 else "Доверенная информация передана третьему лицу."
    await engine.ingest_message(scope_id=PAIR.scope, event_id=event, user_input=text)
    source = MemorySource(
        source_id=sid,
        event_id=event,
        observer_id=PAIR.observer,
        author_id=PAIR.recipient,
        channel="observation",
        kind=kind,
        occurred_at=when,
    )
    raw = (await engine.record_memory_source(PAIR.scope, source=source))["source"]
    ref = Reference(thread=PAIR, source=source, revision=raw["revision"], version=1)
    note = MemoryInterpretation(
        source_id=sid,
        source_revision=ref.revision,
        zone="emotional",
        interpretation_id="assessment",
        meaning_id="rated",
        expected_version=0,
    )
    clock.advance(minutes=1)
    await engine.interpret_memory(PAIR.scope, interpretation=note)
    mark = Mark(PAIR.scope, note, clock.now_utc(), Reading(None, Ratings(trust=trust, readiness=readiness)), topic)
    clock.set_utc(NOW)
    return Link(ref=ref, registered=when, episode=event, cues=(topic,)), Original(ref=ref, text=text), Rating(ref, mark)


def signal(*, focus="b", risk=None):
    parts = (Assessment("warmth", 0.4, "a", focus=focus), Assessment("wariness", 0.4, "a", focus=focus))
    return Stimulus(Step(Episode(PAIR.scope, "today", NOW, parts), 0), "a", "b", risk)


async def inputs(engine, rows):
    rev = (await engine.store.get_expectation_state(PAIR.scope) or {}).get("rev", 0)
    original = {row[0].ref: row[1] for row in rows}

    async def read(ref):
        return original.get(ref)

    args = dict(thread=PAIR, revision=rev, at=NOW)
    return dict(
        request=Request(request_id="paired", event_id="today", goal=TOPIC, **args),
        catalog=Catalog(links=tuple(row[0] for row in rows), **args),
        read=read,
        ratings=tuple(row[2] for row in rows),
        start=NOW,
        initial=BASE,
        baseline=BASE,
    )


async def trial(path, scores):
    async with session(path) as (engine, clock):
        rows = [await add(engine, clock, i, score) for i, score in enumerate(scores)]
        await engine.run_sleep_consolidation(PAIR.scope)
    # The host retains the same independent annotations and originals across a core restart.
    async with session(path) as (engine, _):
        args = await inputs(engine, rows)
        result = await compare(engine, [signal()], **args)
        assert result.profile.status == ("ready" if scores else "unrated")
        # Deliberately exercise the threshold separately from the main matched trial.
        edge = dict(BASE, energy=1.0, loneliness=1.0, creativity=0.914)
        boundary = await compare(engine, [signal()], **{**args, "initial": edge})
        frame = result.adjusted
        return {
            "threshold_probe": {
                "initial": edge,
                "share": boundary.informed.scores["share"],
                "initiative": boundary.informed.initiative.action,
            },
            "trust_inputs": scores,
            "sources": [r.source_id for r in result.profile.evidence],
            "sensitivity": result.profile.sensitivity,
            "weights": {
                f"{p.source}/{p.target}": p.gain for p in frame.packets if p.target in ("anxiety", "withdrawal_147")
            },
            "anxiety": frame.axes["anxiety"].after,
            "withdrawal": frame.axes["withdrawal_147"].after,
            "scores": dict(result.informed.scores),
            "proposal": result.informed.initiative.action,
        }


async def demo():
    histories = {"no_history": [], "support": [9], "breach": [1], "repeated_support": [9, 9, 9], "both": [9, 1]}
    with TemporaryDirectory() as folder:
        return {
            "synthetic": True,
            "phrase": PHRASE,
            "explicit_assessments": {"warmth": 0.4, "wariness": 0.4},
            "histories": {name: await trial(Path(folder) / f"{name}.db", scores) for name, scores in histories.items()},
        }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(demo()), ensure_ascii=False, indent=2))
