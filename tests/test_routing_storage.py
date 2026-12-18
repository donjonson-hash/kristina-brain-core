"""Race two independent writers and a reset against the same routed conversation."""

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from uuid import uuid4

from kristina_brain import DEFAULT_PROFILE, BrainEngine, FixedClock, MemorySource, create_state_store
from kristina_brain.dialogue import apply_assistant_turn
from kristina_brain.expectations import ExpectationConflict

NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)


@asynccontextmanager
async def session(database):
    profile = replace(DEFAULT_PROFILE, memory_routing=True)
    brain = BrainEngine(create_state_store(database), profile=profile, clock=FixedClock(NOW))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


def source(author, event="opening"):
    return MemorySource(
        source_id="line", observer_id="writer", author_id=author, channel="observation",
        event_id=event, kind="reported", occurred_at=NOW,
    )


class RoutingStorage(IsolatedAsyncioTestCase):
    async def test_sqlite(self):
        with TemporaryDirectory() as directory:
            await self.check_race(Path(directory) / "routes.db")

    @skipUnless(os.getenv("TEST_DATABASE_URL"), "PostgreSQL runs in CI")
    async def test_postgres(self):
        await self.check_race(os.environ["TEST_DATABASE_URL"])

    async def check_race(self, database):
        scope = f"writer:{uuid4().hex}/story"
        other = scope + "-other"
        async with session(database) as first, session(database) as second:
            for pair in (scope, other):
                await first.ingest_message(
                    scope_id=pair, event_id="opening", user_input="First line", memory_cues=["token"],
                )
            for expected in ([False, True], [False, False]):
                writes = await asyncio.gather(*(
                    brain.record_memory_source(scope, source=source("alice")) for brain in (first, second)
                ))
                assert sorted(result["applied"] for result in writes) == expected
            notes = (await second.memory_source(scope, source_id="line"))["interpretations"]
            zones = {note["zone"] for note in notes}
            assert "associative" in zones and len(zones) == len(notes)

            # The cue, event and source identifiers deliberately coincide across relationships.
            await second.record_memory_source(other, source=source("bob"))
            for pair, author in ((scope, "alice"), (other, "bob")):
                working = (await first.recall_memory(pair, cues=["token"]))["working"]
                assert [row["origin"]["author_id"] for row in working] == [author]
            assert (await second.clear_expectations(scope))["applied"]
            assert not (await first.recall_memory(scope, cues=["token"]))["working"]
            assert not (await first.memory_source(scope, source_id="line"))["source"]

            # No registered source remains. A reply prepared just before a second
            # reset still holds a private copy of the pending observation.
            await first.ingest_message(
                scope_id=scope, event_id="pending", user_input="Another line", memory_cues=["token"],
            )
            before = await first.store.get_dialogue_state(scope)
            stale = apply_assistant_turn(before, reply_id="late", reply_text="I see.", at=NOW)
            assert stale["_memory_signals"]["observation"]
            assert (await second.clear_expectations(scope))["applied"]
            assert not await first.store.commit_dialogue_state(scope, stale, expected_revision=before["revision"])
            assert await first.store.get_dialogue_state(scope) == {
                key: value for key, value in before.items() if key != "_memory_signals"
            }
            with self.assertRaises(ExpectationConflict):
                await first.record_memory_source(scope, source=source("alice", "pending"))
            remaining = (await first.recall_memory(other, cues=["token"]))["working"]
            assert [row["origin"]["author_id"] for row in remaining] == ["bob"]
