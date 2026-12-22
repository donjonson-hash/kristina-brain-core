"""Synthetic retrospective replay. Run python -m examples.memory_reappraisal."""
from __future__ import annotations

import asyncio
import json
import runpy
from datetime import timedelta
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
from kristina_brain.reappraisal import Mark, at_time
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading

DEMO = runpy.run_path(str(Path(__file__).with_name("roboparty_affect.py")))
BASE = DEMO["BASE"]
SCOPE, OBSERVER, VISITOR = "demo", "observer", "visitor"
# Synthetic annotations supplied by the experimenter. There is no text classifier.
TURNS = (
    ("meeting", "I missed our meeting yesterday.", "broken-promise", 8, None, 2),
    ("explanation", "My train was cancelled.", "travel-disruption", None, -0.5, 8),
    ("correction", "The train ran on time. I chose to stay home.", "explanation-challenged", None, 0.75, 3),
)


async def experiment() -> dict:
    clock = FixedClock(DEMO["START"])
    store = AsyncSQLiteStateStore(":memory:")
    engine = BrainEngine(store, profile=AI_COMPANION_PACK, clock=clock)
    await engine.start()
    try:
        marks = []
        probes = []
        original = None
        for index, (source_id, text, meaning, burden, effect, trust) in enumerate(TURNS):
            event_id = f"turn-{index + 1}"
            await engine.ingest_message(scope_id=SCOPE, event_id=event_id, user_input=text)
            source = MemorySource(
                source_id=source_id, observer_id=OBSERVER, author_id=VISITOR,
                channel="observation", kind="synthetic", event_id=event_id, occurred_at=clock.now_utc(),
            )
            saved = await engine.record_memory_source(SCOPE, source=source)
            if original is None:
                original = saved["source"]
            clock.advance(minutes=1)
            note = MemoryInterpretation(
                source_id=original["source_id"], source_revision=original["revision"],
                interpretation_id=f"reading-{index + 1}", zone="emotional", meaning_id=meaning,
                expected_version=index, basis_source_id=source_id if index else None,
            )
            await engine.interpret_memory(SCOPE, interpretation=note)
            reading = Reading(burden, Ratings(trust=trust, bond=9, readiness=2))
            marks.append(Mark(SCOPE, note, clock.now_utc(), reading, "meeting", effect=effect))
            probes.append(clock.now_utc() + timedelta(minutes=1))
            clock.advance(hours=24)

        withdrawal = MemoryInterpretation(
            source_id=original["source_id"], source_revision=original["revision"],
            interpretation_id="withdraw", zone="emotional", meaning_id=None, expected_version=3,
        )
        await engine.interpret_memory(SCOPE, interpretation=withdrawal)
        probes.append(clock.advance(minutes=1))

        # All four versions already exist. Only knowledge visible at each cutoff may contribute.
        before = await store.load_fast_state(SCOPE)
        journal = await engine.memory_source(SCOPE, source_id=original["source_id"])
        rows = []
        controls = []
        for version, at in enumerate(probes, 1):
            view = await at_time(engine, scope=SCOPE, observer=OBSERVER, recipient=VISITOR,
                                 source_id=original["source_id"], at=at, marks=marks)
            if view is None or view.version != version:
                raise RuntimeError("historical projection selected the wrong version")
            if version in (2, 3):
                # The supporting message has arrived, but its interpretation has not.
                prior = await at_time(engine, scope=SCOPE, observer=OBSERVER, recipient=VISITOR,
                                      source_id=original["source_id"], at=at - timedelta(seconds=90), marks=marks)
                if prior is None or prior.version != version - 1:
                    raise RuntimeError("the supporting event leaked into the earlier view")
                controls.append(prior.burden)
            reminder = view.reminder(event_id=f"reminder-{version}", at=at, strength=1.0)
            frame, = replay(
                (Step(reminder, 0.0),), scope=SCOPE, observer=OBSERVER, recipient=VISITOR,
                start=at, initial=BASE, baseline=BASE, profile=AI_COMPANION_PACK,
            )
            rows.append({
                "version": view.version, "status": view.status, "burden": view.burden,
                "trust": view.record.sample.ratings.trust if view.record else None,
                "readiness": view.record.sample.ratings.readiness if view.record else None,
                "anxiety": round(frame.after["anxiety"], 6),
                "anxiety_delta": round(frame.after["anxiety"] - frame.before["anxiety"], 6),
                "impulses": len(frame.traces),
            })
        current = await engine.memory_source(SCOPE, source_id=original["source_id"])
        if current != journal or current["source"] != original:
            raise RuntimeError("source or interpretation journal changed during replay")
        if before is None or await store.load_fast_state(SCOPE) != before:
            raise RuntimeError("missing or changed live state")
        return {
            "synthetic": True, "baseline_anxiety": BASE["anxiety"], "reminder_strength": 1.0,
            "before_interpretation": controls, "versions": rows, "source_unchanged": True, "fast_state_unchanged": True,
        }
    finally:
        await engine.shutdown()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(experiment()), indent=2, allow_nan=False))
