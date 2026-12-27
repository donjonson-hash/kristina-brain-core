"""Replay an invented encounter offline. No delivery, external appraiser or persistent data."""
import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import (
    DEFAULT_PROFILE,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemoryInterpretation,
    MemorySource,
)
from kristina_brain.appraisal import Appraisal

SCOPE = "writer:reader"


async def replay(path):
    clock = FixedClock(datetime(2026, 1, 10, 9, tzinfo=UTC))
    profile = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, memory_coordinator=True,
                      memory_reappraisal=True, proactive_threshold=0.35)
    brain = BrainEngine(AsyncSQLiteStateStore(path), profile=profile, clock=clock)
    await brain.start()
    try:
        for event, text, reaction in (
            ("book", "The reading is cancelled.", "frustration"),
            ("details", "We moved to an accessible room so everyone can come.", "neutral"),
        ):
            await brain.ingest_message(
                scope_id=SCOPE, event_id=event, user_input=text, memory_cues=[event],
                explicit_appraisal=Appraisal(reaction, 0.5, text, "keep", "reading", ""),
            )
            await brain.record_memory_source(SCOPE, source=MemorySource(
                observer_id="writer", author_id="reader", channel="observation", event_id=event,
                source_id="src." + event, kind="confirmed", occurred_at=clock.now_utc(),
            ))
            clock.advance(minutes=5)
        clock.advance(hours=5)
        original = (await brain.memory_source(SCOPE, source_id="src.book"))["source"]

        async def compare(cues):
            packet = await brain.preview_proactive(SCOPE, memory_cues=cues, variants=[
                {"name": "now"}, {"name": "night", "hours_ahead": 10}, {"name": "tomorrow", "hours_ahead": 24},
            ])
            return {v["name"]: {"decision": v["effective_decision"], **v["memory"]["reappraisal"]}
                    for v in packet["variants"]}

        control = await compare([])
        before = await compare(["book"])
        # Both events were present before either projection. Only the interpretation changes.
        await brain.interpret_memory(SCOPE, interpretation=MemoryInterpretation(
            source_id="src.book", source_revision=original["revision"], expected_version=1,
            zone="emotional", interpretation_id="reconsidered", meaning_id="inclusion",
            valence=0.5, basis_source_id="src.details",
        ))
        after = await compare(["book"])
        assert control == await compare([])
        assert original == (await brain.memory_source(SCOPE, source_id="src.book"))["source"]
        assert control["now"]["decision"]["action"] == "message"
        assert before["now"]["choice"] == "reflect" and before["now"]["without"]["src.book"] == "proceed"
        assert before["tomorrow"]["choice"] == after["now"]["choice"] == "proceed"
        assert after["night"]["decision"]["reason"] == "quiet_hours"
        return {"control": control, "v1": before, "v2": after}
    finally:
        await brain.shutdown()


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(json.dumps(asyncio.run(replay(Path(directory) / "memory.db")), indent=2))
