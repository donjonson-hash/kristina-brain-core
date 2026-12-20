"""Reset must invalidate old evidence even when dialogue and deduplication survive."""

import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import patch
from uuid import uuid4

import pytest

from kristina_brain import BrainEngine, FixedClock, MemorySource, create_state_store
from kristina_brain.expectations import ExpectationConflict

NOW = datetime(2026, 12, 19, 12, tzinfo=UTC)
OPTIONS = [{
    "metric": "stock", "keys": ["stock"], "level": 0, "value": 2.0, "deadline": 12,
    "actions": [{"name": "supply", "cost": 1.0, "limit": 1}],
}]


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "reset.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


@asynccontextmanager
async def session(database):
    brain = BrainEngine(create_state_store(database), clock=FixedClock(NOW))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def observe(brain, scope, event):
    assert (await brain.ingest_message(scope_id=scope, event_id=event, user_input=event))["event_applied"]
    source = MemorySource(
        source_id=f"src.{event}", event_id=event, observer_id="agent", author_id="world",
        channel="observation", kind="observed", occurred_at=NOW,
    )
    assert (await brain.record_memory_source(scope, source=source))["applied"]
    return source


async def learn(brain, scope, prefix):
    start, end = f"{prefix}.start", f"{prefix}.end"
    await observe(brain, scope, start)
    await brain.open_expectation(scope, expectation_id="request", key="stock", source_event_id=start)
    await observe(brain, scope, end)
    resolved = await brain.resolve_expectation(
        scope, expectation_id="request", outcome_event_id=end, outcome="occurred",
    )
    assert resolved["beliefs"]["stock"]["positive"] == 1


async def test_duplicate_and_assistant_reply_cannot_revive_erased_observation(database):
    scope = uuid4().hex
    async with session(database) as brain:
        source = await observe(brain, scope, "before")
        assert (await brain.clear_expectations(scope))["applied"]
        with pytest.raises(ExpectationConflict):
            await brain.open_expectation(scope, expectation_id="old", key="stock", source_event_id="before")
        duplicate = await brain.ingest_message(scope_id=scope, event_id="before", user_input="before")
        assert duplicate["duplicate"] and not duplicate["event_applied"]
        turn = await brain.record_assistant_reply(scope_id=scope, reply_id="later", reply_text="Understood.")
        assert turn["accepted"]

    async with session(database) as brain:
        assert (await brain.memory_source(scope, source_id=source.source_id))["source"] is None
        with pytest.raises(ExpectationConflict):
            await brain.record_memory_source(scope, source=source)
        with pytest.raises(ExpectationConflict):
            await brain.open_expectation(
                scope, expectation_id="other", key="stock", source_event_id="before", delivered_reply_id="later",
            )
        assert await brain.expectations(scope) == {"beliefs": {}, "history": [], "pending": []}
        # The clock is still frozen. A genuinely new observation remains eligible.
        await learn(brain, scope, "after")


async def test_goal_and_command_do_not_cross_reset(database):
    scope = uuid4().hex
    async with session(database) as brain:
        await learn(brain, scope, "old")
        await observe(brain, scope, "choose")
        proposed = await brain.consider_goals(scope, event_id="choose", tick=1, opportunities=OPTIONS)
        goal_id = proposed["active"]["goal_id"]
        await observe(brain, scope, "ready")
        claim = await brain.claim_goal(scope, goal_id=goal_id, event_id="ready", tick=2, opportunities=OPTIONS)
        command_id = claim["command"]["command_id"]
        await observe(brain, scope, "receipt")
        assert (await brain.clear_expectations(scope))["applied"]
        assert (await brain.record_assistant_reply(scope_id=scope, reply_id="ack", reply_text="OK."))["accepted"]

    async with session(database) as brain:
        replay = await brain.consider_goals(scope, event_id="receipt", tick=3, opportunities=OPTIONS)
        assert not replay["applied"] and replay["command"] is None
        with pytest.raises(ExpectationConflict):
            await brain.claim_goal(scope, goal_id=goal_id, event_id="receipt", tick=3, opportunities=OPTIONS)
        with pytest.raises(ExpectationConflict):
            await brain.record_goal_step(scope, command_id=command_id, event_id="receipt", executed=True)
        assert await brain.goals(scope) == {"active": None, "history": []}
        await learn(brain, scope, "fresh")
        await observe(brain, scope, "new-choice")
        decision = await brain.consider_goals(scope, event_id="new-choice", tick=4, opportunities=OPTIONS)
        assert decision["active"]["evidence"] == ["fresh.end"] and decision["active"]["goal_id"] != goal_id


async def test_open_rechecks_reset_after_losing_compare_and_swap(database):
    scope = uuid4().hex
    async with session(database) as writer, session(database) as clearer:
        await observe(writer, scope, "request")
        commit = writer.store.commit_expectation_state
        interrupted = False

        async def clear_before_first_commit(*args, **kwargs):
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                assert (await clearer.clear_expectations(scope))["applied"]
            return await commit(*args, **kwargs)

        with patch.object(writer.store, "commit_expectation_state", clear_before_first_commit):
            with pytest.raises(ExpectationConflict):
                await writer.open_expectation(scope, expectation_id="old", key="stock", source_event_id="request")
        assert interrupted
        assert await clearer.expectations(scope) == {"beliefs": {}, "history": [], "pending": []}
        assert (await clearer.memory_source(scope, source_id="src.request"))["source"] is None
