"""Replay archived rows without letting newer records from other observers hide them."""

import os
from uuid import uuid4

import pytest

from kristina_brain import create_state_store


@pytest.fixture(params=["sqlite", "postgres"])
async def archive(request, tmp_path):
    database = tmp_path / "observer.db"
    if request.param == "postgres":
        if not os.getenv("TEST_DATABASE_URL"):
            pytest.skip("PostgreSQL runs in CI")
        database = os.environ["TEST_DATABASE_URL"]
    store = create_state_store(database)
    try:
        await store.initialize()
        yield store
    finally:
        await store.close()


async def append(store, scope, index, observer, cue="decision", *, revision=None):
    # Simulate an imported archive with sparse dialogue revisions and no owner cues.
    key = f"row-{index}"
    revision = revision or 3 * index
    source = {
        "observer_id": observer, "source_id": key, "revision": revision,
        "channel": "reply", "delivery_id": key, "event_id": key,
    }
    notes = [
        {"interpretation_id": f"n-{v}", "source_id": key, "source_revision": revision,
         "version": v, "zone": "emotional", "sequence": v}
        for v in (1, 2)
    ] if index == 1 else []
    assert await store.commit_expectation_state(
        scope, {}, expected_rev=index - 1, memory_write=source, memory_cues=[cue, "extra"], memory_notes=notes,
    )


async def test_owner_filter_precedes_limit_and_cursor_preserves_complete_entries(archive):
    scope = uuid4().hex
    for index in range(1, 66):
        await append(archive, scope, index, "writer")
    await append(archive, scope, 66, "other")
    await append(archive, scope, 67, "writer", "decision-extra")
    await append(archive, uuid4().hex, 1, "writer")

    page = archive.find_observer_page
    first = await page(scope, "decision", "writer")
    assert [row["source"]["revision"] for row in first] == list(range(195, 3, -3))
    last = first[-1]["source"]
    cursor = last["revision"], last["source_id"]
    await append(archive, scope, 68, "writer")
    tail = await page(scope, "decision", "writer", after=cursor)
    assert tail == await archive.find_memory_entries(scope, [], source_ids=["row-1"], limit=1)
    assert tail[0]["cues"] == ["decision", "extra"]
    assert [n["version"] for n in tail[0]["interpretations"]] == [2]
    assert not await page(scope, "decision", "writer", after=(3, "row-1"))
    assert not await page(scope, "decision", "missing")
    other = await page(scope, "decision", "other", limit=1)
    assert [row["source"]["revision"] for row in other] == [198]


async def test_equal_revisions_cannot_hide_a_receipt_at_the_boundary(archive, monkeypatch):
    from kristina_brain import _journal

    scope = uuid4().hex
    for i in range(1, 5):
        await append(archive, scope, i, "writer", revision=9 if i < 4 else 3)
    monkeypatch.setattr(_journal, "_PAGE", 2)
    rows = await _journal.journal(archive, scope, "writer", "decision")
    assert [r["source"]["source_id"] for r in rows] == ["row-1", "row-2", "row-3", "row-4"]
