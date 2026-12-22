"""Synthetic comparison using isolated SQLite stores. Run python -m examples.explanation_replay."""
from __future__ import annotations

import asyncio
import json
import runpy
from datetime import UTC, datetime
from pathlib import Path

from kristina_brain import (
    AI_COMPANION_PACK,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemoryInterpretation,
    MemorySource,
)
from kristina_brain.affect_contour import Step, replay
from kristina_brain.credibility import Statement, assess, check_key, conduct_key, freeze
from kristina_brain.reappraisal import Mark, at_time
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading

SCOPE, OBSERVER, PERSON, TOPIC = "demo", "observer", "visitor", "meeting"


async def branch(positive: bool, *, apply: bool = False, kept: bool | None = None) -> dict:
    clock = FixedClock(datetime(2000, 1, 1, 10, tzinfo=UTC))
    engine = BrainEngine(AsyncSQLiteStateStore(":memory:"), profile=AI_COMPANION_PACK, clock=clock)
    await engine.start()

    async def observe(name, author, text):
        when = clock.advance(minutes=1)
        event = f"event-{name}"
        await engine.ingest_message(scope_id=SCOPE, event_id=event, user_input=text)
        source = MemorySource(source_id=name, observer_id=OBSERVER, author_id=author, channel="observation",
                              event_id=event, kind="synthetic", occurred_at=when)
        saved = await engine.record_memory_source(SCOPE, source=source)
        return saved["source"]

    def describe(proposal):
        return {key: getattr(proposal, key) for key in ("prior", "score", "allowance", "reason", "effect", "burden")}

    try:
        for i in range(4):
            claim = await observe(f"claim-{i}", PERSON, f"Train {i} was cancelled.")
            await engine.open_expectation(SCOPE, expectation_id=f"test-{i}", key=check_key(PERSON, TOPIC),
                                          source_event_id=claim["event_id"])
            result = await observe(f"check-{i}", "rail", f"Train {i} " + ("was cancelled." if positive else "ran."))
            await engine.resolve_expectation(SCOPE, expectation_id=f"test-{i}", outcome_event_id=result["event_id"],
                                             outcome="occurred" if positive else "did_not_occur")
        if kept is not None:
            for i in range(4):
                plan = await observe(f"plan-{i}", PERSON, "I will come to the meeting.")
                await engine.open_expectation(SCOPE, expectation_id=f"act-{i}", key=conduct_key(PERSON, TOPIC),
                                              source_event_id=plan["event_id"])
                action = await observe(f"act-{i}", "host", "Visitor arrived." if kept else "Visitor did not arrive.")
                await engine.resolve_expectation(SCOPE, expectation_id=f"act-{i}", outcome_event_id=action["event_id"],
                                                 outcome="occurred" if kept else "did_not_occur")
        clock.advance(minutes=1)
        history = await freeze(engine, scope=SCOPE, observer=OBSERVER, person=PERSON, topic=TOPIC)
        source = await observe("absence", PERSON, "I missed our meeting.")
        initial = MemoryInterpretation(source_id="absence", source_revision=source["revision"],
                                       interpretation_id="initial", zone="emotional", meaning_id="missed", expected_version=0)
        clock.advance(minutes=1)
        await engine.interpret_memory(SCOPE, interpretation=initial)
        mark = Mark(SCOPE, initial, clock.advance(minutes=1), Reading(8, Ratings(4, 9, 2)), TOPIC)

        await observe("explanation", PERSON, "Train 7 was cancelled.")
        explanation = Statement("explanation", PERSON, "train7.day1", "status", "cancelled", clock.advance(minutes=1), SCOPE)

        async def probe(evidence, stance="reconsider"):
            return await assess(engine, history=history, source_id="absence", marks=(mark,), explanation=explanation,
                                evidence=evidence, at=clock.advance(minutes=1), stance=stance)

        words = await probe(())
        await observe("schedule", "rail", "Train 7 was cancelled.")
        check = Statement("schedule", "rail", "train7.day1", "status", "cancelled", clock.advance(minutes=1), SCOPE)
        confirmed = await probe((check,))
        if apply:
            # This separate branch commits only the selected interpretation in a disposable store.
            note = MemoryInterpretation(source_id="absence", source_revision=source["revision"],
                                        interpretation_id="reconsidered", zone="emotional", meaning_id="disruption",
                                        expected_version=1, basis_source_id="explanation")
            updated = confirmed.as_mark(note)
            clock.advance(minutes=1)
            await engine.interpret_memory(SCOPE, interpretation=note)
            view = await at_time(engine, scope=SCOPE, observer=OBSERVER, recipient=PERSON, source_id="absence",
                                 at=clock.advance(minutes=1), marks=(mark, updated))
            if view is None or view.version != 2 or view.burden != confirmed.burden:
                raise RuntimeError("replay disagrees with the selected proposal")
            base = runpy.run_path(str(Path(__file__).with_name("roboparty_affect.py")))["BASE"]
            reminder = view.reminder(event_id="probe", at=view.at, strength=1)
            frame, = replay((Step(reminder, 0),), scope=SCOPE, observer=OBSERVER, recipient=PERSON,
                            start=view.at, initial=base, baseline=base, profile=AI_COMPANION_PACK)
            assert view.record is not None
            return {"status": view.status, "version": view.version, "burden": view.burden,
                    "anxiety": frame.after["anxiety"], "trust": view.record.sample.ratings.trust,
                    "readiness": view.record.sample.ratings.readiness}

        keep = await probe((check,), "keep")
        await observe("retraction", PERSON, "Train 7 ran after all.")
        conflict = Statement("retraction", PERSON, "train7.day1", "status", "ran", clock.advance(minutes=1), SCOPE)
        opposed = await probe((check, conflict))
        return {"words": describe(words), "confirmed": describe(confirmed),
                "keep": describe(keep), "self_contradiction": describe(opposed)}
    finally:
        await engine.shutdown()


async def experiment() -> dict:
    return {"synthetic": True, "four_positive": await branch(True), "four_negative": await branch(False),
            "kept_commitments": await branch(True, kept=True), "missed_commitments": await branch(True, kept=False),
            "applied_positive_confirmation": await branch(True, apply=True)}


if __name__ == "__main__":
    print(json.dumps(asyncio.run(experiment()), indent=2, allow_nan=False))
