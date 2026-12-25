"""A private wish must survive retries without becoming a job, a goal or a delivery."""
import asyncio
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from kristina_brain import DEFAULT_PROFILE, BrainEngine, FixedClock, MemorySource
from kristina_brain.appraisal import Appraisal
from kristina_brain.expectations import ExpectationConflict
from kristina_brain.postgres_store import create_state_store

NOW = datetime(2026, 1, 10, 9, tzinfo=UTC)
FIRST = "Мы отменили вечернее чтение."
LATER = "Мы не отменили вечернее чтение."


@asynccontextmanager
async def session(db, clock):
    profile = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, memory_coordinator=True,
                      memory_reappraisal=True, memory_reflection=True, memory_revisit=True, memory_desire=True)
    brain = BrainEngine(create_state_store(str(db)), clock=clock, profile=profile)
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def seed(brain, scope, *, contradiction=True):
    for event, text, feeling in (("book", FIRST, "frustration"), ("news", LATER if contradiction else FIRST, "neutral")):
        await brain.ingest_message(
            scope_id=scope, event_id=event, user_input=text, memory_cues=["reading", "evening"],
            explicit_appraisal=Appraisal(feeling, 0.5, text, "keep", "reading", ""),
        )
        await brain.record_memory_source(scope, source=MemorySource(
            source_id=event, event_id=event, channel="observation", author_id="reader", observer_id="writer",
            kind="confirmed", occurred_at=brain.clock.now_utc(),
        ))
        brain.clock.advance(minutes=5)


async def wishes(brain, scope):
    return (await brain.store.get_expectation_state(scope) or {}).get("private_desires", [])


async def check_private(brain, scope, tick):
    assert "reservation_id" not in tick
    assert not tick["memory"]["working"]
    assert not any(s in tick["fast_state_for_llm"] for s in ("book", "news", "чтение", "private_desires"))
    assert not await brain.intentions.list_for_scope(scope)
    goals = await brain.goals(scope)
    assert not goals["active"] and not goals["history"]
    assert not (await brain.store.get_expectation_state(scope)).get("prospects", {}).get("pending")


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_one_wish_per_memory_version_despite_concurrent_ticks_and_restarts(tmp_path, backend):
    if backend == "postgres" and not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    db = tmp_path / "race.db" if backend == "sqlite" else os.environ["TEST_DATABASE_URL"]
    scope, clock = uuid4().hex, FixedClock(NOW)
    async with session(db, clock) as first, session(db, clock) as second:
        await seed(first, scope)
        assert not await wishes(first, scope)
        clock.advance(hours=1)
        before = await first.store.get_expectation_state(scope)
        ticks = await asyncio.gather(first.heartbeat_tick(scope), second.heartbeat_tick(scope))
        assert (await first.store.get_expectation_state(scope))["rev"] == before["rev"] + 1
        birth, = await wishes(second, scope)
        assert (birth["source_id"], birth["basis_source_id"]) == ("book", "news")
        assert birth["status"] == "wish" and birth["decisions"] == []
        created, = [t for t in ticks if t["memory"]["revisit"]["status"] == "revise"]
        assert created["memory"]["desire"]["status"] == "wish"
        for tick in ticks:
            await check_private(first, scope, tick)
    async with session(db, clock) as brain:
        # Reads and repeated ticks at the instant of birth cannot make a decision.
        await brain.preview_proactive(scope, variants=[{"name": "future", "hours_ahead": 2}])
        await brain.heartbeat_tick(scope)
        assert await wishes(brain, scope) == [birth]
        clock.advance(hours=1)
        await check_private(brain, scope, await brain.heartbeat_tick(scope))
        decided, = await wishes(brain, scope)
        assert len(decided["decisions"]) == 1
    async with session(db, clock) as brain:
        await check_private(brain, scope, await brain.heartbeat_tick(scope))
        assert await wishes(brain, scope) == [decided]
        await brain.clear_expectations(scope)


async def test_same_ids_in_separate_relationships_and_reset_without_resurrection(tmp_path):
    async with session(tmp_path / "pairs.db", FixedClock(NOW)) as brain:
        await seed(brain, "a")
        await seed(brain, "b", contradiction=False)
        brain.clock.advance(hours=1)
        await brain.heartbeat_tick("a")
        await brain.heartbeat_tick("b")
        assert len(await wishes(brain, "a")) == 1
        assert not await wishes(brain, "b")
        peer = await brain.store.get_expectation_state("b")
        await brain.clear_expectations("a")
        brain.clock.advance(hours=1)
        await brain.heartbeat_tick("a")
        assert not await wishes(brain, "a")
        assert await brain.store.get_expectation_state("b") == peer


async def test_rejected_review_rolls_back_wish_and_retry_creates_exactly_one(tmp_path):
    db = tmp_path / "rollback.db"
    async with session(db, FixedClock(NOW)) as brain:
        await seed(brain, "a")
        brain.clock.advance(hours=1)
        before = await brain.store.get_expectation_state("a")
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("""
                CREATE TRIGGER fail_review BEFORE INSERT ON brain_memory_interpretations
                WHEN NEW.zone = 'emotional' AND NEW.version = 2
                BEGIN SELECT RAISE(ABORT, 'injected failure after state write'); END
            """)
            with pytest.raises(ExpectationConflict):
                await brain.heartbeat_tick("a")
            conn.execute("DROP TRIGGER fail_review")
        assert await brain.store.get_expectation_state("a") == before
        assert not await wishes(brain, "a")
        await brain.heartbeat_tick("a")
        assert len(await wishes(brain, "a")) == 1


async def test_erasure_between_private_choice_and_commit_wins(tmp_path, monkeypatch):
    db, clock = tmp_path / "erased.db", FixedClock(NOW)
    async with session(db, clock) as reader, session(db, clock) as eraser:
        await seed(reader, "a")
        clock.advance(hours=1)
        await reader.heartbeat_tick("a")
        assert len(await wishes(reader, "a")) == 1
        clock.advance(hours=1)
        commit = reader.store.commit_expectation_state
        erased = False

        async def interrupt(*args, **kwargs):
            nonlocal erased
            if not erased:
                erased = True
                await eraser.clear_expectations("a")
            return await commit(*args, **kwargs)

        monkeypatch.setattr(reader.store, "commit_expectation_state", interrupt)
        tick = await reader.heartbeat_tick("a")
        assert erased and not await wishes(reader, "a")
        assert tick["memory"]["desire"]["status"] == "none"
        assert "source_id" not in tick["memory"]["desire"]
        assert await reader.store.get_memory_entry("a", "book") is None
        assert "reservation_id" not in tick
