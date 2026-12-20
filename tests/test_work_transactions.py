"""Work history across independent writers, relationships and resets."""

import asyncio
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from kristina_brain import (
    DEFAULT_PROFILE,
    BrainEngine,
    FixedClock,
    MemorySource,
    WorkRevision,
    create_state_store,
)
from kristina_brain.expectations import ExpectationConflict

NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)
OPENING = WorkRevision(work_id="book", previous=None)


@asynccontextmanager
async def session(database):
    profile = replace(DEFAULT_PROFILE, memory_routing=True)
    brain = BrainEngine(create_state_store(database), profile=profile, clock=FixedClock(NOW))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


@pytest.fixture(params=["sqlite", "postgres"])
async def writers(request, tmp_path):
    if request.param == "postgres" and not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    database = tmp_path / "works.db" if request.param == "sqlite" else os.environ["TEST_DATABASE_URL"]
    async with session(database) as first, session(database) as second:
        yield first, second


async def deliver(brain, scope, source_id, reply_id):
    reply = await brain.record_assistant_reply(scope_id=scope, reply_id=reply_id, reply_text="A draft.")
    assert reply["accepted"]
    return MemorySource(
        source_id=source_id, observer_id="writer", author_id="writer", channel="reply", kind="statement",
        event_id=reply_id, delivery_id=f"receipt.{reply_id}", occurred_at=NOW,
    )


def edit(ref):
    return WorkRevision(work_id="book", previous=ref)


async def test_concurrent_retries_and_rebinding(writers):
    first, second = writers
    scope = f"writer:{uuid4().hex}/story"
    opening = await deliver(first, scope, "a", "opening")
    writes = await asyncio.gather(*(
        writer.record_memory_source(scope, source=opening, work_revision=OPENING) for writer in writers
    ))
    assert sorted(result["applied"] for result in writes) == [False, True]
    assert writes[0]["source"] == writes[1]["source"]
    revision = writes[0]["source"]["revision"]

    ref = (await first.work_versions(scope, observer_id="writer", work_id="book")).latest.ref
    draft = await deliver(second, scope, "b", "edit")
    saved = await second.record_memory_source(scope, source=draft, work_revision=edit(ref))
    assert saved["applied"]
    assert not (await first.record_memory_source(scope, source=draft, work_revision=edit(ref)))["applied"]
    with pytest.raises(ExpectationConflict):
        await first.record_memory_source(scope, source=draft, work_revision=WorkRevision(work_id="other", previous=None))
    assert (await second.work_versions(scope, observer_id="writer", work_id="other")).status == "unavailable"
    book = await first.work_versions(scope, observer_id="writer", work_id="book")
    assert book.status == "ok"
    assert (book.first.source, book.first.revision) == (opening, revision)
    assert (book.latest.source, book.latest.revision) == (draft, saved["source"]["revision"])


async def test_reset_is_scoped_and_old_predecessor_cannot_bind_to_reused_id(writers):
    first, second = writers
    scope = f"writer:{uuid4().hex}/story"
    other = scope + "-other"
    for pair in (scope, other):
        opening = await deliver(first, pair, "a", "opening")
        assert (await first.record_memory_source(pair, source=opening, work_revision=OPENING))["applied"]
    old = await second.work_versions(scope, observer_id="writer", work_id="book")
    # Same source ID, revision, work ID and author. The foreign handle must still fail.
    foreign = await first.work_versions(other, observer_id="writer", work_id="book")
    assert foreign.first.revision == old.first.revision
    pending = await deliver(first, scope, "unused", "pending")
    with pytest.raises(ExpectationConflict):
        await first.record_memory_source(scope, source=pending, work_revision=edit(foreign.first.ref))
    assert (await second.clear_expectations(scope))["applied"]
    cleared = await first.work_versions(scope, observer_id="writer", work_id="book")
    assert cleared.status == "unavailable" and cleared.first is cleared.latest is None

    replacement = await deliver(first, scope, "a", "replacement")
    saved = await first.record_memory_source(scope, source=replacement, work_revision=OPENING)
    revision = saved["source"]["revision"]
    assert revision != old.first.revision
    ref = (await first.work_versions(scope, observer_id="writer", work_id="book")).latest.ref
    draft = await deliver(second, scope, "b", "edit")
    with pytest.raises(ExpectationConflict):
        await second.record_memory_source(scope, source=draft, work_revision=edit(old.first.ref))
    assert (await first.memory_source(scope, source_id="b"))["source"] is None
    assert (await first.record_memory_source(scope, source=draft, work_revision=edit(ref)))["applied"]
    current = await second.work_versions(scope, observer_id="writer", work_id="book")
    assert (current.first.source, current.latest.source) == (replacement, draft)
    untouched = await second.work_versions(other, observer_id="writer", work_id="book")
    assert untouched.status == "ok" and untouched.first.source == untouched.latest.source == opening
