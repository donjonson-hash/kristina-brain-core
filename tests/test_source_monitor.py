"""Resolve routed references against delivered turns on the live SQLite journal."""

from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from kristina_brain import (
    DEFAULT_PROFILE,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemoryInterpretation,
    MemorySource,
)
from kristina_brain.source_monitor import monitor_sources

NOW = datetime(2026, 1, 4, 18, tzinfo=UTC)


@asynccontextmanager
async def session(db, routing=True):
    profile = replace(DEFAULT_PROFILE, memory_routing=routing)
    brain = BrainEngine(AsyncSQLiteStateStore(db), profile=profile, clock=FixedClock(NOW))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def reply(brain, key, *, scope="story", kind="statement", cue="token", at=NOW):
    accepted = await brain.record_assistant_reply(
        scope_id=scope, reply_id=f"turn.{key}", reply_text="Private words", memory_cues=[cue],
    )
    assert accepted["accepted"]
    source = MemorySource(
        source_id=key, observer_id="writer", author_id="writer", channel="reply",
        event_id=f"turn.{key}", delivery_id=f"receipt.{key}", kind=kind, occurred_at=at,
    )
    saved = await brain.record_memory_source(scope, source=source)
    return source, saved["source"]["revision"]


async def scan(brain, scope="story", observer="writer"):
    return await monitor_sources(brain, scope, observer_id=observer, cues=["token"])


def refused(snapshot, statements, edits):
    choice = snapshot.before_edit(statements=statements, edits=edits)
    assert choice.status in {"ambiguous", "unavailable"} and choice.source_id is None


async def test_dialogue_order_beats_recall_rank_and_identical_timestamps(tmp_path):
    db = tmp_path / "story.db"
    async with session(db) as brain:
        original = await reply(brain, "z-original")
        edit = await reply(brain, "m-edit")
        recap = await reply(brain, "a-recap")

    async with session(db) as brain:
        before = await brain.store.get_expectation_state("story")
        snapshot = await scan(brain)
        assert snapshot.status == "ok" and await snapshot.is_current(brain, "story")
        assert isinstance(snapshot.sources, tuple)
        assert [(s.source, s.revision) for s in snapshot.sources] == [original, edit, recap]
        choice = snapshot.before_edit(statements={"z-original", "a-recap"}, edits={"m-edit"})
        assert (choice.status, choice.source_id) == ("quote", "z-original")
        refused(snapshot, {"a-recap"}, {"m-edit"})
        assert before == await brain.store.get_expectation_state("story")


async def test_competing_or_incomplete_references_cannot_select_a_quote(tmp_path):
    async with session(tmp_path / "story.db") as brain:
        for key in ("one", "two", "edit", "again"):
            await reply(brain, key)
        await reply(brain, "unrelated", cue="other")
        snapshot = await scan(brain)
        assert {s.source.source_id for s in snapshot.sources} == {"one", "two", "edit", "again"}
        for statements, edits in (({"one", "two"}, {"edit"}), ({"one"}, {"edit", "again"})):
            choice = snapshot.before_edit(statements=statements, edits=edits)
            assert (choice.status, choice.source_id) == ("ambiguous", None)
        refused(snapshot, {"one", "edit"}, {"edit"})
        refused(snapshot, {"one", "unrelated"}, {"edit"})
        refused(snapshot, {"one"}, {"edit", "missing"})
        refused(snapshot, {"one"}, set())
        refused(snapshot, set(), {"edit"})


async def test_conflicting_timestamps_and_shared_alias_block_attribution(tmp_path):
    async with session(tmp_path / "story.db") as brain:
        await reply(brain, "original")
        await reply(brain, "edit", at=NOW - timedelta(seconds=1))
        snapshot = await scan(brain)
        choice = snapshot.before_edit(statements={"original"}, edits={"edit"})
        assert (choice.status, choice.source_id) == ("ambiguous", None)

        await brain.ingest_message(scope_id="story", event_id="names", user_input="Names")
        await brain.observe_scene(
            "story", event_id="names", source="observed",
            facts=[{"subject": who, "relation": "alias", "value": "token"} for who in ("host", "guest")],
        )
        collision = await scan(brain)
        assert collision.status == "ambiguous" and not collision.sources


async def test_dream_or_another_authors_words_cannot_fill_either_role(tmp_path):
    async with session(tmp_path / "story.db") as brain:
        await reply(brain, "first")
        await reply(brain, "image", kind="dream")
        await brain.ingest_message(
            scope_id="story", event_id="heard", user_input="Private words", memory_cues=["token"],
        )
        await brain.record_memory_source("story", source=MemorySource(
            source_id="report", observer_id="writer", author_id="reader", channel="observation",
            event_id="heard", kind="reported", occurred_at=NOW,
        ))
        await reply(brain, "last")
        snapshot = await scan(brain)
        assert {s.source.source_id for s in snapshot.sources} == {"first", "image", "report", "last"}
        for key in ("image", "report"):
            refused(snapshot, {key}, {"last"})
            refused(snapshot, {"first"}, {key})


async def test_acceptance_without_a_receipt_and_disabled_routing(tmp_path):
    db = tmp_path / "story.db"
    async with session(db) as brain:
        draft = await brain.record_assistant_reply(
            scope_id="story", reply_id="draft", reply_text="Private draft", memory_cues=["token"],
        )
        assert draft["accepted"] and not (await scan(brain)).sources
        await reply(brain, "sent")
        assert (await scan(brain)).sources
    async with session(db, routing=False) as brain:
        assert not (await scan(brain)).sources


async def test_withdrawal_and_reset_invalidate_only_the_matching_relationship(tmp_path):
    db = tmp_path / "story.db"
    async with session(db) as brain, session(db) as second:
        # Both scopes have the same receipt, cue, author and revision.
        for scope in ("story", "other"):
            await reply(brain, "line", scope=scope)
        snapshot, other = await scan(brain), await scan(brain, "other")
        assert not (await scan(brain, observer="reader")).sources
        assert not (await scan(brain, "unknown")).sources
        assert not await snapshot.is_current(brain, "other")

        (line,) = snapshot.sources
        await second.interpret_memory("story", interpretation=MemoryInterpretation(
            source_id="line", source_revision=line.revision, interpretation_id="withdraw",
            zone="associative", expected_version=1, meaning_id=None,
        ))
        assert not await snapshot.is_current(brain, "story")
        assert not (await scan(brain)).sources
        assert (await brain.memory_source("story", source_id="line"))["source"]
        assert await other.is_current(brain, "other")
        assert (await second.clear_expectations("other"))["applied"]
        assert not await other.is_current(brain, "other")
        assert not (await scan(brain, "other")).sources


async def test_reset_between_attention_and_receipt_lookup_rejects_the_entire_read(tmp_path, monkeypatch):
    async with session(tmp_path / "race.db") as brain:
        await reply(brain, "first")
        await reply(brain, "edit")
        read = brain.store.find_memory_entries

        async def clear_after_lookup(*args, **kwargs):
            rows = await read(*args, **kwargs)
            if kwargs.get("source_ids"):
                await brain.clear_expectations("story")
            return rows

        monkeypatch.setattr(brain.store, "find_memory_entries", clear_after_lookup)
        snapshot = await scan(brain)
        assert snapshot.status == "stale" and not snapshot.sources
        refused(snapshot, {"first"}, {"edit"})


async def test_one_forged_revision_does_not_let_the_other_candidate_win(tmp_path, monkeypatch):
    async with session(tmp_path / "mismatch.db") as brain:
        for key in ("first", "alternative", "edit"):
            await reply(brain, key)
        recall = brain.recall_memory

        async def corrupt(*args, **kwargs):
            view = await recall(*args, **kwargs)
            for hit in view["working"]:
                if hit["source_id"] == "first":
                    hit["origin"]["revision"] = True  # In Python True == 1.
            return view

        monkeypatch.setattr(brain, "recall_memory", corrupt)
        result = await scan(brain)
        assert result.status == "stale" and not result.sources
        refused(result, {"alternative"}, {"edit"})
