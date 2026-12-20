"""A quiet thought borrows only this observer's sources and leaves no trace in the world."""

import os
from dataclasses import replace
from uuid import uuid4

import pytest
from test_preview_isolation import NOON, PROFILE, session, snapshot

from kristina_brain import MemoryInterpretation, MemorySource
from kristina_brain.imagination import preview_imagination


async def fiction(brain, scope, writer, source_id, text):
    sent = await brain.record_assistant_reply(
        scope_id=scope, reply_id="reply.one", reply_text=text, memory_cues=["lemon"],
    )
    assert sent["accepted"]
    saved = await brain.record_memory_source(scope, source=MemorySource(
        source_id=source_id, observer_id=writer, author_id=writer, event_id="reply.one",
        channel="reply", kind="fiction", delivery_id="one", occurred_at=NOON,
    ))
    return saved["source"]["revision"]


async def state(store, scope):
    result = await snapshot(store, scope)
    result["sources"] = await store.find_memory_entries(scope, ["lemon"], limit=16)
    return result


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_free_imagination_is_private_repeatable_and_read_only(backend, tmp_path):
    database = tmp_path / "quiet.db"
    if backend == "postgres":
        if not os.getenv("TEST_DATABASE_URL"):
            pytest.skip("PostgreSQL runs in CI")
        database = os.environ["TEST_DATABASE_URL"]

    left, right = uuid4().hex, uuid4().hex
    async with session(database, replace(PROFILE, memory_routing=True)) as brain:
        # Even the event, delivery, cue, clock and revisions coincide across two relationships.
        revision = await fiction(brain, left, "writer", "orchard", "В саду выросли лимоны размером с луну.")
        await fiction(brain, right, "other", "harbor", "Лимон превратился в корабль и вышел в море.")
        before = {s: await state(brain.store, s) for s in (left, right)}

        # No incoming message, cue, preferred theme or suggested future on this tick.
        views = {}
        for scope, owner, source, wrong in (
            (left, "writer", "orchard", "other"), (right, "other", "harbor", "writer"),
        ):
            current = await preview_imagination(brain, scope, observer_id=owner, seed=69)
            views[scope] = current
            assert current.status == "imagined"
            first = current.branches[0].fragments[0]
            assert first.source_id == source and first.kind == "fiction"
            assert {f.source_id for b in current.branches for f in b.fragments} == {source}
            assert await current.is_current(brain, scope, observer_id=owner)
            assert not await current.is_current(brain, scope, observer_id=wrong)
            unavailable = await preview_imagination(brain, scope, observer_id=wrong, seed=69)
            assert unavailable.status == "unavailable" and not unavailable.branches

        view, neighbor = views[left], views[right]
        assert not await view.is_current(brain, right, observer_id="other")
        assert await preview_imagination(brain, left, observer_id="writer", seed=69) == view
        assert {s: await state(brain.store, s) for s in (left, right)} == before

        # Withdrawing a reading alone leaves the dialogue revision unchanged.
        await brain.interpret_memory(left, interpretation=MemoryInterpretation(
            source_id="orchard", source_revision=revision, interpretation_id="withdraw",
            zone="creative", expected_version=1, meaning_id=None,
        ))
        assert not await view.is_current(brain, left, observer_id="writer")
        assert await neighbor.is_current(brain, right, observer_id="other")
        assert await state(brain.store, right) == before[right]
        await brain.clear_expectations(right)
        assert not await neighbor.is_current(brain, right, observer_id="other")
