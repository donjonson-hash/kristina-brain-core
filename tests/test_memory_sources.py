"""Provenance, interpretation history and failure boundaries on the real state stores."""

import asyncio
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from uuid import uuid4

from kristina_brain import BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.expectations import ExpectationConflict
from kristina_brain.postgres_store import create_state_store

NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)
TARGET = {"subject": "cup", "relation": "contains", "value": "lemon"}


def source(**changes):
    return MemorySource.model_validate({
        "source_id": "line", "observer_id": "writer", "author_id": "reader",
        "event_id": "turn", "channel": "observation", "kind": "reported", "occurred_at": NOW,
        **changes,
    })


def reply(**changes):
    return source(**{
        "channel": "reply", "kind": "statement", "author_id": "writer",
        "source_id": "reply-line", "delivery_id": "receipt", **changes,
    })


def note(**changes):
    return MemoryInterpretation.model_validate({
        "source_id": "line", "source_revision": 1, "interpretation_id": "n1",
        "zone": "emotional", "meaning_id": "calm", "expected_version": 0, **changes,
    })


@asynccontextmanager
async def session(db):
    brain = BrainEngine(create_state_store(db), clock=FixedClock(NOW))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def ingest(brain, scope, event="turn"):
    result = await brain.ingest_message(scope_id=scope, event_id=event, user_input="Private incoming words")
    assert result["event_applied"]


class MemorySources(IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "memory.db"

    async def test_promise_after_sleep_and_restart(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "memory_sources.py"
        await run_path(str(example))["replay"](self.db)

    async def test_sqlite_transactions(self):
        await self.check_transactions(self.db)
        with closing(sqlite3.connect(self.db)) as db:
            for table in ("brain_memory_sources", "brain_memory_interpretations"):
                assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0

    @skipUnless(os.getenv("TEST_DATABASE_URL"), "PostgreSQL runs in CI")
    async def test_postgres_transactions(self):
        await self.check_transactions(os.environ["TEST_DATABASE_URL"])

    async def check_transactions(self, database):
        scope = f"writer:{uuid4().hex}/story:1"
        async with session(database) as first, session(database) as second:
            await ingest(first, scope)
            results = await asyncio.gather(*(
                b.record_memory_source(scope, source=source()) for b in (first, second)
            ))
            assert sorted(r["applied"] for r in results) == [False, True]
            assert results[0]["source"] == results[1]["source"]
            original = results[0]["source"]
            assert "Private" not in str(original)
            assert not (await second.record_memory_source(
                scope, source=source(occurred_at=NOW.astimezone(timezone(timedelta(hours=5, minutes=30))))
            ))["applied"]
            # Different metadata and different source IDs for the same event both fail.
            before = await first.store.get_expectation_state(scope)
            for invalid in (source(kind="confirmed"), source(author_id="other"), source(source_id="alias")):
                with self.assertRaises(ExpectationConflict):
                    await first.record_memory_source(scope, source=invalid)
                assert await first.store.get_expectation_state(scope) == before

            # Two writers race for version 1 in the same zone, with different interpretation IDs.
            writes = await asyncio.gather(
                first.interpret_memory(scope, interpretation=note()),
                second.interpret_memory(scope, interpretation=note(interpretation_id="n2", meaning_id="tense")),
                return_exceptions=True,
            )
            assert sum(isinstance(w, ExpectationConflict) for w in writes) == 1
            winner = next(w["interpretation"] for w in writes if isinstance(w, dict))
            await ingest(second, scope, "correction")
            with self.assertRaises(ExpectationConflict):
                await first.record_memory_source(scope, source=source(event_id="correction", source_id="why",
                                                                     observer_id="different"))
            await second.record_memory_source(scope, source=source(event_id="correction", source_id="why"))
            edit = note(interpretation_id="n3", meaning_id="nervous", expected_version=1, basis_source_id="why")
            await first.interpret_memory(scope, interpretation=edit)
            await second.interpret_memory(scope, interpretation=note(
                interpretation_id="n4", meaning_id=None, expected_version=2,
            ))
            with self.assertRaises(ExpectationConflict):
                await first.interpret_memory(scope, interpretation=note(
                    interpretation_id="n5", expected_version=3, basis_source_id="outside",
                ))

        async with session(database) as brain:
            before = await brain.store.get_expectation_state(scope)
            assert not (await brain.record_memory_source(scope, source=source()))["applied"]
            assert not (await brain.interpret_memory(scope, interpretation=edit))["applied"]
            with self.assertRaises(ExpectationConflict):
                await brain.interpret_memory(scope, interpretation=note(interpretation_id="n3", expected_version=3))
            view = await brain.memory_source(scope, source_id="line")
            assert view["source"] == original and view["interpretations"][0] == winner
            assert [n["version"] for n in view["interpretations"]] == [1, 2, 3]
            assert view["interpretations"][-1]["meaning_id"] is None
            assert await brain.store.get_expectation_state(scope) == before
            assert (await brain.clear_expectations(scope))["applied"]
            assert not (await brain.memory_source(scope, source_id="line"))["source"]
            with self.assertRaises(ExpectationConflict):
                await brain.interpret_memory(scope, interpretation=edit)
            with self.assertRaises(ExpectationConflict):
                await brain.record_memory_source(scope, source=source(event_id="correction", source_id="why"))

    async def test_origin_controls_projection_even_with_same_id_on_both_channels(self):
        async with session(self.db) as brain:
            for kind in ("reported", "hypothesis", "dream", "fiction", "uncertain", "synthetic"):
                scope = f"story:{kind}"
                await ingest(brain, scope)
                accepted = await brain.record_assistant_reply(scope_id=scope, reply_id="turn", reply_text="Private")
                assert accepted["accepted"]
                saved = await brain.record_memory_source(scope, source=source(kind=kind))
                assert saved["source"]["revision"] == 1
                await brain.record_memory_source(scope, source=reply(kind="dream"))
                with self.assertRaises(ExpectationConflict):
                    await brain.observe_scene(scope, event_id="turn", source="confirmed", facts=[TARGET])
                with self.assertRaises(ExpectationConflict):
                    await brain.remember_intention(
                        scope, reply_id="turn", intention_id="bad", topic="lemon", target=TARGET, not_before_tick=1,
                    )
                scene = await brain.observe_scene(scope, event_id="turn", source=kind, facts=[TARGET])
                assert not scene["facts"] and scene["leads"][0]["source_id"] == "line"
                await brain.record_dream(scope, reply_id="turn", facts=[TARGET], cues=["image"])
                await brain.run_sleep_consolidation(scope)
                view = await brain.recall_memory(scope, cues=["image"], probe=[TARGET])
                assert view["probe"]["status"] == "unknown"
                assert view["working"][0]["source_id"] == "reply-line"
                assert (await brain.memory_source(scope, source_id="line"))["source"]["kind"] == kind

    async def test_correction_changes_active_evidence_without_rewriting_its_source(self):
        async with session(self.db) as brain:
            scope = "story:visit"
            await ingest(brain, scope)
            old = await brain.record_memory_source(scope, source=source(kind="confirmed"))
            await brain.observe_scene(scope, event_id="turn", source="confirmed", facts=[TARGET], episode_id="cafe")
            await ingest(brain, scope, "change")
            await brain.record_memory_source(scope, source=source(
                kind="observed", event_id="change", source_id="new",
            ))
            await brain.observe_scene(
                scope, event_id="change", source="observed", episode_id="cafe",
                facts=[{**TARGET, "value": "tea", "replaces": "turn"}],
            )
            recall = await brain.recall_memory(scope, episode_id="cafe", probe=[TARGET])
            assert recall["probe"]["status"] == "contradicted"
            assert recall["probe"]["slots"][0]["evidence"]["source_id"] == "new"
            assert recall["working"][0]["source_id"] == "new"
            assert (await brain.memory_source(scope, source_id="line"))["source"] == old["source"]
            assert (await brain.recall_memory(scope, probe=[TARGET]))["probe"]["status"] == "unknown"

    async def test_no_retroactive_relabelling_or_double_spending_a_receipt(self):
        async with session(self.db) as brain:
            scope = "story:writer"
            await ingest(brain, scope)
            await brain.observe_scene(scope, event_id="turn", source="observed", facts=[TARGET])
            with self.assertRaises(ExpectationConflict):
                await brain.record_memory_source(scope, source=source(kind="fiction"))
            for event_id in ("turn", "another"):
                assert (await brain.record_assistant_reply(
                    scope_id=scope, reply_id=event_id, reply_text="A draft",
                ))["accepted"]
                if event_id == "turn":
                    await brain.record_memory_source(scope, source=reply(kind="fiction"))
                else:
                    with self.assertRaises(ExpectationConflict):
                        await brain.record_memory_source(scope, source=reply(event_id=event_id, source_id="another"))
                    assert not (await brain.memory_source(scope, source_id="another"))["source"]

    def test_source_does_not_accept_free_text_or_mismatched_authorship(self):
        for invalid in (
            {"author_id": "writer"}, {"author_id": "a full name"}, {"event_id": "bad\n"},
            {"occurred_at": datetime(2026, 1, 1)}, {"delivery_id": "not-a-reply"},
            {"channel": "reply", "author_id": "writer", "kind": "statement"},
            {"channel": "reply", "delivery_id": "receipt", "kind": "statement"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                source(**invalid)
