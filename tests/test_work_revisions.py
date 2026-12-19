"""Explicit version links survive intervening messages, without guessing from their prose."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from runpy import run_path

import pytest
from pydantic import ValidationError

from kristina_brain import (
    DEFAULT_PROFILE,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemoryInterpretation,
    MemorySource,
    RevisionRef,
    WorkRevision,
)
from kristina_brain.expectations import ExpectationConflict

EXAMPLE = run_path(str(Path(__file__).parents[1] / "examples" / "work_revisions.py"))
NOW = datetime(2026, 12, 18, 1, tzinfo=UTC)
FIRST = WorkRevision(work_id="atlas", previous=None)


@pytest.fixture
async def brain(tmp_path):
    engine = BrainEngine(AsyncSQLiteStateStore(tmp_path / "work.db"), clock=FixedClock(NOW),
                         profile=replace(DEFAULT_PROFILE, memory_routing=True))
    await engine.start()
    try:
        yield engine
    finally:
        await engine.shutdown()


async def deliver(brain, key, kind="statement", when=NOW):
    result = await brain.record_assistant_reply(
        scope_id="one", reply_id=key, reply_text="The same words.", memory_cues=["unrelated"],
    )
    assert result["accepted"]
    return MemorySource(
        source_id=key, observer_id="writer", author_id="writer", channel="reply", event_id=key,
        kind=kind, delivery_id=f"receipt.{key}", occurred_at=when,
    )


async def save(brain, key, previous=None, work="atlas"):
    record = await brain.record_memory_source(
        "one", source=await deliver(brain, key), work_revision=WorkRevision(work_id=work, previous=previous),
    )
    return RevisionRef.in_scope("one", source_id=key, revision=record["source"]["revision"])


async def read(brain, observer="writer", work="atlas"):
    return await brain.work_versions("one", observer_id=observer, work_id=work)


async def unlist(brain, ref):
    await brain.interpret_memory("one", interpretation=MemoryInterpretation(
        source_id=ref.source_id, source_revision=ref.revision, interpretation_id="hide", zone="associative",
        meaning_id=None, expected_version=1,
    ))


async def test_demo_quotes_the_original_after_sleep_restart_and_late_recollection(tmp_path):
    result = await EXAMPLE["demo"](tmp_path / "demo.db")
    assert (result.status, result.text) == ("quote", "Там было две чашки.")


async def test_exact_predecessor_and_work_identity_beyond_attention_window(brain):
    start = await save(brain, "opening")
    other = await save(brain, "other", work="other")
    previous = start
    for i in range(24):
        previous = await save(brain, f"edit{i}", previous)
    assert (await read(brain, work="other")).latest.ref == other
    assert (await read(brain, observer="peer")).first is None
    original = await read(brain)
    assert original.first.ref == start and original.latest.ref == previous
    assert original.latest.previous.source_id == "edit22"
    assert not await original.is_current(brain, "different")
    source = await deliver(brain, "pending")
    for ref in (None, other, start, RevisionRef.in_scope("one", source_id="edit23", revision=start.revision)):
        with pytest.raises(ExpectationConflict):
            await brain.record_memory_source("one", source=source, work_revision=WorkRevision(work_id="atlas", previous=ref))
    assert (await brain.memory_source("one", source_id="pending"))["source"] is None
    await brain.record_memory_source("one", source=source, work_revision=WorkRevision(work_id="atlas", previous=previous))
    assert not await original.is_current(brain, "one")
    assert (await read(brain)).latest.source == source


async def test_non_authoring_events_cannot_change_or_relabel_a_work(brain):
    with pytest.raises(ValidationError):
        WorkRevision.model_validate({"work_id": "atlas"})  # An original requires explicit null.
    first = await save(brain, "a")
    change = WorkRevision(work_id="atlas", previous=first)
    for kind in ("dream", "hypothesis", "fiction", "uncertain"):
        source = await deliver(brain, kind, kind)
        with pytest.raises(ExpectationConflict):
            await brain.record_memory_source("one", source=source, work_revision=change)
        await brain.record_memory_source("one", source=source)
    earlier = await deliver(brain, "earlier", when=NOW - timedelta(seconds=1))
    with pytest.raises(ExpectationConflict):
        await brain.record_memory_source("one", source=earlier, work_revision=change)
    retelling = await deliver(brain, "late")
    saved = await brain.record_memory_source("one", source=retelling)
    assert "work_revision" not in saved["source"]
    with pytest.raises(ExpectationConflict):
        await brain.record_memory_source("one", source=retelling, work_revision=change)
    view = await read(brain)
    assert view.first.ref == view.latest.ref == first
    with pytest.raises(ExpectationConflict):
        await brain.record_memory_source("one", source=view.first.source)  # Cannot strip a link.


async def test_withdrawn_endpoints_never_fall_back_to_another_edition(brain):
    a = await save(brain, "a")
    b = await save(brain, "b", a)
    await unlist(brain, b)
    assert (await read(brain)).latest is None
    c = await save(brain, "c", b)
    current = await read(brain)
    assert (current.first.ref, current.latest.ref) == (a, c)
    await unlist(brain, a)
    assert not await current.is_current(brain, "one")
    assert (await read(brain)).first is None


async def test_mismatched_host_receipt_and_reset_during_resolution_fail_closed(brain, monkeypatch):
    a = await save(brain, "a")
    await save(brain, "b", a)

    async def quote(resolve):
        return await EXAMPLE["before_edits"](brain, "one", observer_id="writer", work_id="atlas", resolve=resolve)

    broken = await quote(lambda s: None if s.delivery_id == "receipt.b" else ("original", False))
    assert broken.status == "stale" and broken.text is None
    assert (await quote(lambda s: ("original", True))).status == "visible"
    assert (await quote(lambda s: ("x" * 241, False))).status == "unavailable"
    query = brain.store.find_memory_entries
    calls = 0

    async def change_while_reading(*args, **kwargs):
        nonlocal calls
        rows = await query(*args, **kwargs)
        calls += 1
        if calls == 2:
            await brain.clear_expectations("one")
        return rows

    monkeypatch.setattr(brain.store, "find_memory_entries", change_while_reading)
    result = await quote(lambda s: pytest.fail("stale work must not reach the host"))
    assert result.status == "stale" and result.text is None


@pytest.mark.parametrize("advance", [False, True])
async def test_retry_when_an_identical_writer_commits_just_after_lookup(brain, monkeypatch, advance):
    source = await deliver(brain, "a")
    real = brain.store.get_memory_entry
    winner = None

    async def race(*args, **kwargs):
        nonlocal winner
        row = await real(*args, **kwargs)
        monkeypatch.setattr(brain.store, "get_memory_entry", real)
        winner = await brain.record_memory_source("one", source=source, work_revision=FIRST)
        if advance:
            await deliver(brain, "next")
        return row

    monkeypatch.setattr(brain.store, "get_memory_entry", race)
    retry = await brain.record_memory_source("one", source=source, work_revision=FIRST)
    assert winner["applied"] and not retry["applied"] and winner["source"] == retry["source"]


async def test_witness_required_for_an_original_and_no_inference_from_chat(brain):
    await brain.ingest_message(scope_id="one", event_id="heard", user_input="In the first version there were 23.")
    peer = MemorySource(
        source_id="heard", observer_id="writer", author_id="reader",
        event_id="heard", kind="reported", channel="observation", occurred_at=NOW,
    )
    with pytest.raises(ExpectationConflict):
        await brain.record_memory_source("one", source=peer, work_revision=FIRST)
    await brain.record_memory_source("one", source=peer)
    old = await brain.record_memory_source("one", source=await deliver(brain, "unlinked"))
    source = await deliver(brain, "changed")
    missing = RevisionRef.in_scope("one", source_id="unlinked", revision=old["source"]["revision"])
    with pytest.raises(ExpectationConflict):
        await brain.record_memory_source("one", source=source, work_revision=WorkRevision(work_id="atlas", previous=missing))
    await brain.record_memory_source("one", source=source)
    result = await read(brain)
    assert result.status == "unavailable" and result.first is result.latest is None


async def test_opt_in_does_not_reclassify_unrouted_turns(tmp_path):
    brain = BrainEngine(AsyncSQLiteStateStore(tmp_path / "plain.db"), clock=FixedClock(NOW))
    await brain.start()
    try:
        source = await deliver(brain, "a")
        with pytest.raises(ExpectationConflict):
            await brain.record_memory_source("one", source=source, work_revision=FIRST)
        assert (await brain.record_memory_source("one", source=source))["applied"]
        assert (await read(brain)).status == "unavailable"
    finally:
        await brain.shutdown()
