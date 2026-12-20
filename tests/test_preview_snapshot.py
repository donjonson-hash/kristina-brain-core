"""Read-only preview snapshots pin one database version and release the connection."""

import asyncio
import os
import sqlite3
from uuid import uuid4

import pytest

from kristina_brain import AsyncSQLiteStateStore, create_state_store
from kristina_brain.state_store import SnapshotStore


@pytest.fixture(params=["sqlite", "postgres"])
async def stores(request, tmp_path):
    database = tmp_path / "preview.db"
    if request.param == "postgres":
        if not os.getenv("TEST_DATABASE_URL"):
            pytest.skip("PostgreSQL runs in CI")
        database = os.environ["TEST_DATABASE_URL"]
    reader, writer = create_state_store(database), create_state_store(database)
    try:
        await reader.initialize()
        await writer.initialize()
        assert isinstance(reader, SnapshotStore)
        yield reader, writer
    finally:
        await reader.close()
        await writer.close()


async def test_snapshot_never_mixes_committed_versions(stores):
    reader, writer = stores
    scope = uuid4().hex
    await writer.save_dialogue_state(scope, {"revision": 1})
    async with reader.read_snapshot():
        # Even the first business read must see the version at snapshot entry.
        async with writer.ingest_transaction(scope, scope):
            await writer.save_dialogue_state(scope, {"revision": 2})
            await writer.save_homeostasis_state(scope, {"energy": 0.5})
        assert await reader.get_dialogue_state(scope) == {"revision": 1}
        assert await reader.get_homeostasis_state(scope) is None
        with pytest.raises(RuntimeError):
            async with reader.read_snapshot():
                pytest.fail("nested snapshot admitted")
        with pytest.raises(RuntimeError):
            async with reader.ingest_transaction(scope, scope):
                pytest.fail("writer admitted into snapshot")
    assert await reader.get_dialogue_state(scope) == {"revision": 2}
    assert await reader.get_homeostasis_state(scope) == {"energy": 0.5}


async def test_snapshot_rejects_writes_and_releases_after_failure(stores):
    reader, writer = stores
    scope = uuid4().hex
    if isinstance(reader, AsyncSQLiteStateStore):
        error = sqlite3.OperationalError
    else:
        import asyncpg

        error = asyncpg.ReadOnlySQLTransactionError
    with pytest.raises(error):
        async with reader.read_snapshot():
            await reader.save_homeostasis_state(scope, {"energy": 0.2})
    assert await writer.get_homeostasis_state(scope) is None
    await reader.save_homeostasis_state(scope, {"energy": 0.7})
    assert await writer.get_homeostasis_state(scope) == {"energy": 0.7}


async def test_cancellation_releases_snapshot_and_restores_write_access(stores):
    reader, writer = stores
    scope = uuid4().hex
    ready = asyncio.Event()

    async def pause():
        async with reader.read_snapshot():
            await reader.get_dialogue_state(scope)
            ready.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(pause())
    try:
        await asyncio.wait_for(ready.wait(), timeout=10)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    await asyncio.wait_for(reader.save_homeostasis_state(scope, {"energy": 1.0}), timeout=10)
    assert await writer.get_homeostasis_state(scope) == {"energy": 1.0}
