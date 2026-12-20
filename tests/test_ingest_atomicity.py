"""One committed observation per (relationship, event), including after a late failure."""

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from kristina_brain import DEFAULT_PROFILE, Appraisal, BrainEngine, FixedClock, create_state_store

NOW = datetime(2026, 12, 19, 12, tzinfo=UTC)
PROFILE = replace(DEFAULT_PROFILE, memory_routing=True, adaptive_learning=True)
APPRAISAL = Appraisal(
    reaction="warmth", intensity=0.8, source_quote="Привет", interest_action="open",
    topic="travel", reflection="A welcome", detected_location="Stockholm", environment_cue="rain",
)


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "ingest.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


@asynccontextmanager
async def session(database, profile=PROFILE):
    brain = BrainEngine(create_state_store(database), profile=profile, clock=FixedClock(NOW))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def ingest(brain, pair, event="hello"):
    return await brain.ingest_message(
        scope_id=pair, affect_scope=pair + ".shared", event_id=event,
        user_input="Привет", explicit_appraisal=APPRAISAL, memory_cues=["welcome"],
    )


async def snapshot(brain, pair):
    """Compare all persisted effects across pairs, ignoring only scope names and generated task IDs."""
    store = brain.store
    affect = pair + ".shared"
    return {
        "fast": await store.load_fast_state(affect),
        "modes": await store.load_modes(affect),
        "contact": replace(await store.get_proactive_schedule(affect), scope_id="shared"),
        "schedule": replace(await store.get_proactive_schedule(pair), scope_id="pair"),
        "world": replace(await store.get_world_anchor(pair), scope_id="pair"),
        "intentions": [
            replace(item, scope_id="pair", intention_id="generated") for item in await store.list_intentions(pair)
        ],
        "learning": await store.get_learning_state(pair),
        "energy": await store.get_homeostasis_state(pair),
        "graph": await store.load_neural_graph(pair),
        "dialogue": await store.get_dialogue_state(pair),
    }


async def test_late_failure_then_restart_matches_single_ingest(database):
    control, retry = uuid4().hex, uuid4().hex
    async with session(database) as brain:
        for pair in (control, retry):
            await brain.record_external_proactive(pair, affect_scope=pair + ".shared")
        brain.clock.advance(minutes=1)
        before = await snapshot(brain, retry)
        single = await ingest(brain, control)
        assert single["scheduled_intention_id"] and single["learning_outcome"]["outcome"] == "replied"
        expected = await snapshot(brain, control)
        with patch.object(brain, "_commit_dialogue", AsyncMock(return_value=False)), pytest.raises(RuntimeError):
            await ingest(brain, retry)

    async with session(database) as restarted:
        restarted.clock.advance(minutes=1)
        assert await snapshot(restarted, retry) == before
        result = await ingest(restarted, retry)
        assert result["event_applied"] and result["mode_event_applied"]
        assert result["scheduled_intention_id"] and result["learning_outcome"] == single["learning_outcome"]
        assert await snapshot(restarted, retry) == expected


async def test_cancel_after_dialogue_write_is_invisible_to_another_connection(database):
    pair = uuid4().hex
    async with session(database) as writer, session(database) as reader:
        before = await snapshot(reader, pair)
        written = asyncio.Event()
        commit = writer._commit_dialogue

        async def pause_after_write(*args, **kwargs):
            assert await commit(*args, **kwargs)
            written.set()
            await asyncio.Event().wait()

        with patch.object(writer, "_commit_dialogue", pause_after_write):
            task = asyncio.create_task(ingest(writer, pair))
            try:
                await asyncio.wait_for(written.wait(), timeout=10)
                assert await asyncio.wait_for(snapshot(reader, pair), timeout=10) == before
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        assert await snapshot(reader, pair) == before
        assert (await ingest(reader, pair))["mode_event_applied"]


async def test_two_connections_same_event_and_distinct_events_with_same_text(database):
    control, pair = uuid4().hex, uuid4().hex
    async with session(database) as first, session(database) as second:
        await ingest(first, control)
        results = await asyncio.wait_for(asyncio.gather(ingest(first, pair), ingest(second, pair)), timeout=10)
        assert sum(result["event_applied"] for result in results) == 1
        assert sum(bool(result.get("duplicate")) for result in results) == 1
        assert await snapshot(second, pair) == await snapshot(first, control)

        next_turn = await ingest(second, pair, "another-hello")
        assert next_turn["event_applied"] and next_turn["mode_event_applied"]
        assert next_turn["dialogue_state"]["revision"] == 2
        after = await snapshot(second, pair)
        assert (await ingest(first, pair))["duplicate"]
        assert await snapshot(first, pair) == after


async def test_replayed_event_cannot_rewind_game_clock(database):
    pair = uuid4().hex
    async with session(database, replace(PROFILE, clock="game")) as brain:
        for event, hour in (("morning", 8), ("evening", 19)):
            await brain.ingest_message(scope_id=pair, event_id=event, user_input="Hello", game_hour=hour)
        before = await brain.store.load_fast_state(pair)
        assert before["game_clock"]["hour"] == 19
        replay = await brain.ingest_message(scope_id=pair, event_id="morning", user_input="Hello", game_hour=8)
        assert replay["duplicate"]
        assert await brain.store.load_fast_state(pair) == before


async def test_replayed_event_cannot_rebind_shared_character(database):
    pair, affect, old, new = (uuid4().hex for _ in range(4))
    async with session(database) as brain:
        await brain.set_character(old, {"display_name": "Guard"})
        await brain.set_character(new, {"display_name": "Writer"})
        event = dict(scope_id=pair, affect_scope=affect, event_id="hello", user_input="Hi", character_id=old)
        assert (await brain.ingest_message(**event))["event_applied"]
        await brain.bind_scope(affect, new)
        assert (await brain.ingest_message(**event))["duplicate"]
        assert await brain.store.get_scope_character(affect) == new
        assert (await brain.profile_for(pair, affect_scope=affect)).display_name == "Writer"


async def test_model_wait_holds_no_write_lock_and_competing_retry_waits_for_commit(database):
    pair, other = uuid4().hex, uuid4().hex
    started, finish = asyncio.Event(), asyncio.Event()
    event = dict(scope_id=pair, event_id="model", user_input="Привет")

    async def delayed(*args, **kwargs):
        started.set()
        await finish.wait()
        return APPRAISAL

    async with session(database) as first, session(database) as second:
        first.appraiser = AsyncMock()
        first.appraiser.assess_event.side_effect = delayed
        second.appraiser = AsyncMock()
        second.appraiser.assess_event.return_value = APPRAISAL
        owner = asyncio.create_task(first.ingest_message(**event))
        try:
            await asyncio.wait_for(started.wait(), 5)
            # The lease on this input must not stall another chat, even on the same connection.
            assert (await asyncio.wait_for(ingest(first, other), 5))["event_applied"]
            waiter = asyncio.create_task(second.ingest_message(**event))
            # Same store as the waiter. A real database round trip allows it to contend.
            await asyncio.wait_for(ingest(second, other, "later"), 5)
            assert not waiter.done()
        finally:
            finish.set()
        first_result, second_result = await asyncio.wait_for(asyncio.gather(owner, waiter), 10)
        assert first_result["event_applied"] and second_result["duplicate"]
        first.appraiser.assess_event.assert_awaited_once()
        second.appraiser.assess_event.assert_not_awaited()


async def test_failed_rebinding_restores_previous_character_and_cache(database):
    pair, old, new = (uuid4().hex for _ in range(3))
    async with session(database) as brain:
        await brain.set_character(old, {"display_name": "Guard"})
        await brain.set_character(new, {"display_name": "Writer"})
        await brain.bind_scope(pair, old)
        assert (await brain.profile_for(pair)).display_name == "Guard"
        event = dict(scope_id=pair, event_id="switch", user_input="Hi", character_id=new)
        with patch.object(brain, "_commit_dialogue", AsyncMock(return_value=False)), pytest.raises(RuntimeError):
            await brain.ingest_message(**event)
        assert await brain.store.get_scope_character(pair) == old
        assert (await brain.profile_for(pair)).display_name == "Guard"
        assert (await brain.ingest_message(**event))["event_applied"]
        assert (await brain.profile_for(pair)).display_name == "Writer"


async def test_parallel_distinct_chats_update_shared_affect_twice(database):
    pair, other, shared = (uuid4().hex for _ in range(3))
    async with session(database) as first, session(database) as second:
        async def turn(brain, scope):
            return await brain.ingest_message(
                scope_id=scope, affect_scope=shared, event_id="one", user_input="Hello",
                explicit_appraisal=APPRAISAL,
            )

        results = await asyncio.wait_for(asyncio.gather(turn(first, pair), turn(second, other)), 10)
        assert all(r["event_applied"] and r["mode_event_applied"] for r in results)
        fast = await second.store.load_fast_state(shared)
        assert len(fast["recent_experiences"]) == 2
        assert (await first.store.get_dialogue_state(pair))["revision"] == 1
        assert (await second.store.get_dialogue_state(other))["revision"] == 1
