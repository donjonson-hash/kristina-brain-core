"""Expectation state survives reconnects and rejects stale writes, including after a reset."""

import asyncio
import os
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

import pytest

from kristina_brain.postgres_store import AsyncPostgresStateStore, create_state_store
from kristina_brain.state_store import AsyncSQLiteStateStore, StateStore


async def _exercise_dialogue_cas(first: StateStore, second: StateStore, scope: str) -> None:
    assert not await first.commit_dialogue_state(scope, {"revision": 8}, expected_revision=7)
    assert await second.get_dialogue_state(scope) is None
    assert not await first.commit_expectation_state(
        scope, {"pending": ["missing"]}, expected_rev=0, expected_dialogue_revision=1
    )
    assert await second.get_expectation_state(scope) is None

    turns = [{"revision": 1, "last_user_event_id": event} for event in ("arrival", "notice")]
    results = await asyncio.gather(
        first.commit_dialogue_state(scope, turns[0], expected_revision=0),
        second.commit_dialogue_state(scope, turns[1], expected_revision=0),
    )
    assert results.count(True) == 1
    original = turns[results.index(True)]
    assert await first.get_dialogue_state(scope) == original
    pending = {"pending": ["arrival"]}
    assert not await first.commit_expectation_state(scope, pending, expected_rev=0, expected_dialogue_revision=0)
    assert await first.commit_expectation_state(scope, pending, expected_rev=0, expected_dialogue_revision=1)

    # A delayed reply and a delayed observation both read revision 1. A new input wins.
    new_turn = {"revision": 2, "last_user_event_id": "departure"}
    assert await second.commit_dialogue_state(scope, new_turn, expected_revision=1)
    assert not await first.commit_dialogue_state(
        scope, {**original, "revision": 2, "last_reply_id": "late"}, expected_revision=1
    )
    assert await second.get_dialogue_state(scope) == new_turn
    assert not await first.commit_expectation_state(scope, {}, expected_rev=1, expected_dialogue_revision=1)
    assert await second.get_expectation_state(scope) == {**pending, "rev": 1}
    assert not await first.commit_expectation_state(scope, {}, expected_rev=0, expected_dialogue_revision=2)
    assert await first.commit_expectation_state(scope, {}, expected_rev=1, expected_dialogue_revision=2)

    # The legacy save API still accepts a snapshot without a revision.
    await first.save_dialogue_state(scope, {"scene": "legacy"})
    assert await second.get_dialogue_state(scope) == {"scene": "legacy"}
    assert await second.commit_dialogue_state(scope, turns[0], expected_revision=0)


async def _exercise_cas(database: str | Path) -> None:
    scope = f"t$blue$npc:guide:p:{uuid.uuid4().hex}"
    other = scope.replace("$blue$", "$green$")
    first, second = create_state_store(database), create_state_store(database)
    try:
        await first.initialize()
        await second.initialize()
        assert isinstance(second, (AsyncSQLiteStateStore, AsyncPostgresStateStore))
        await _exercise_dialogue_cas(first, second, f"{scope}:dialogue")
        assert not await first.commit_expectation_state(scope, {"lost": True}, expected_rev=7)
        assert await second.get_expectation_state(scope) is None

        for rev in (0, 1):
            # Both writers share the same snapshot. A competing first insert must be safe too.
            zones = ("Africa/Casablanca", "Asia/Colombo")
            offers = [
                {"events": [f"наблюдение-{rev}-{n}"], "scene": {"agent_timezone": zone}, "rev": 99}
                for n, zone in enumerate(zones)
            ]
            results = await asyncio.gather(
                first.commit_expectation_state(scope, offers[0], expected_rev=rev),
                second.commit_expectation_state(scope, offers[1], expected_rev=rev),
            )
            assert results.count(True) == 1
            expected = {**offers[results.index(True)], "rev": rev + 1}
            assert await second.get_expectation_state(scope) == expected
            assert await first.get_expectation_state(other) is None
            assert await second.get_scene_timezone(scope) == zones[results.index(True)]
            assert await second.get_scene_timezone(other) is None

        assert await second.commit_expectation_state(scope, {}, expected_rev=2)
        assert await second.get_scene_timezone(scope) is None
        # A worker holding the previous state cannot bring back a cleared episode.
        assert not await first.commit_expectation_state(scope, expected, expected_rev=2)
        assert not await first.commit_expectation_state(scope, expected, expected_rev=0)
    finally:
        await first.close()
        await second.close()

    restored = create_state_store(database)
    try:
        await restored.initialize()
        assert await restored.get_expectation_state(scope) == {"rev": 3}
        assert await restored.commit_expectation_state(scope, {"events": []}, expected_rev=3)
        assert await restored.get_expectation_state(scope) == {"events": [], "rev": 4}
    finally:
        await restored.close()


async def test_sqlite_upgrade_preserves_learning_and_isolates_expectations(tmp_path: Path) -> None:
    db = tmp_path / "existing.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "CREATE TABLE brain_learning_states (scope_id TEXT PRIMARY KEY, state_json TEXT NOT NULL, "
            "rev INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL)"
        )
        conn.execute("INSERT INTO brain_learning_states VALUES ('old', ?, 4, CURRENT_TIMESTAMP)", ('{"n":5}',))

    await _exercise_cas(db)
    store = AsyncSQLiteStateStore(db)
    try:
        await store.initialize()
        assert await store.get_learning_state("old") == {"n": 5, "rev": 4}
        assert await store.get_expectation_state("old") is None
    finally:
        await store.close()


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL not set — PG runs in CI")
async def test_postgres_expectations_concurrent_writes_and_reset() -> None:
    await _exercise_cas(os.environ["TEST_DATABASE_URL"])
