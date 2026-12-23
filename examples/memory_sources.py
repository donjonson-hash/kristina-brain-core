"""One delivered promise, two readings, three independent outcomes. Offline SQLite replay."""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemoryInterpretation, MemorySource
from kristina_brain.expectations import ExpectationConflict

WORDS = "Завтра я прочитаю тебе главу своей книги."
TARGET = {"subject": "chapter-3", "relation": "read", "value": "aloud"}
START = datetime(2026, 1, 1, 20, tzinfo=UTC)
DUE = datetime(2026, 1, 2, 8, tzinfo=UTC)


@asynccontextmanager
async def session(path, clock):
    engine = BrainEngine(AsyncSQLiteStateStore(path), clock=clock)
    await engine.start()
    try:
        yield engine
    finally:
        await engine.shutdown()


async def replay(path: Path) -> None:
    clock = FixedClock(START)
    journal = {}  # The host resolves scope + source_id. Never query another relationship.
    original = {}
    scenarios = ("reported", "withdrawn", "completed")
    async with session(path, clock) as brain:
        for case in scenarios:
            scope = f"writer:1/reader:{case}"
            accepted = await brain.record_assistant_reply(scope_id=scope, reply_id="reply1", reply_text=WORDS)
            assert accepted["accepted"]
            # Simulated delivery receipt. Acceptance alone would not be enough.
            journal[scope, "line1"] = WORDS
            saved = await brain.record_memory_source(scope, source=MemorySource(
                source_id="line1", channel="reply", event_id="reply1", delivery_id="receipt1",
                observer_id="writer", author_id="writer", kind="statement", occurred_at=START,
            ))
            original[scope] = saved["source"]
            for zone, meaning in (("episodic", "first-reading"), ("emotional", "excited")):
                await brain.interpret_memory(scope, interpretation=MemoryInterpretation(
                    source_id="line1", source_revision=saved["source"]["revision"], zone=zone,
                    interpretation_id=meaning, meaning_id=meaning, expected_version=0,
                ))
            await brain.remember_intention(
                scope, reply_id="reply1", intention_id="read", topic="chapter", not_before=DUE, target=TARGET,
            )
            for i in range(28):
                await brain.ingest_message(scope_id=scope, event_id=f"later{i}", user_input="Next page")
            await brain.run_sleep_consolidation(scope)
            assert not (await brain.recall_memory(scope))["working"]

    clock.set_utc(DUE)
    async with session(path, clock) as brain:
        for case in scenarios:
            scope = f"writer:1/reader:{case}"
            ready = await brain.recall_memory(scope, probe=[TARGET])
            assert ready["working"][0]["source_id"] == "line1" and ready["probe"]["status"] == "unknown"
            await brain.ingest_message(scope_id=scope, event_id="morning", user_input="News")
            kind = "confirmed" if case == "completed" else "reported"
            await brain.record_memory_source(scope, source=MemorySource(
                source_id="line2", channel="observation", event_id="morning",
                observer_id="writer", author_id="reader", kind=kind, occurred_at=DUE,
            ))
            if case != "withdrawn":
                await brain.observe_scene(scope, event_id="morning", source=kind, facts=[TARGET])
            try:
                await brain.resolve_intention_memory(
                    scope, intention_id="read", event_id="morning",
                    outcome="withdrawn" if case == "withdrawn" else "completed",
                )
            except ExpectationConflict:
                if case != "reported":
                    raise
            await brain.interpret_memory(scope, interpretation=MemoryInterpretation(
                source_id="line1", source_revision=original[scope]["revision"], zone="emotional",
                interpretation_id="update", meaning_id="reflective", expected_version=1, basis_source_id="line2",
            ))
            view = await brain.memory_source(scope, source_id="line1")
            assert view["source"] == original[scope]
            assert journal[scope, view["source"]["source_id"]] == WORDS
            assert [n["meaning_id"] for n in view["interpretations"]] == ["first-reading", "excited", "reflective"]
            status = view["intentions"][0]["status"]
            verdict = (await brain.recall_memory(scope, probe=[TARGET]))["probe"]["status"]
            assert status == ("pending" if case == "reported" else case)
            if case != "reported":
                assert view["intentions"][0]["outcome_source_id"] == "line2"
            assert verdict == ("verified" if case == "completed" else "unknown")
            print(f"{case:10}  plan={status:10}  target={verdict:8}  source=unchanged")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(replay(Path(tmp) / "sources.db"))
