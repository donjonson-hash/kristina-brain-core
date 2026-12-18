"""Three offline checks of implicit routing. No model, messenger, manual zones or sends."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.profile import DEFAULT_PROFILE

NOW = datetime(2026, 1, 4, 18, tzinfo=UTC)
SCOPE = "writer:1/reader:1"
LEMON = {"subject": "cup", "relation": "contains", "value": "lemon"}
CHAPTER = {"subject": "chapter", "relation": "read", "value": "aloud"}


@asynccontextmanager
async def session(path):
    engine = BrainEngine(
        AsyncSQLiteStateStore(path), profile=replace(DEFAULT_PROFILE, memory_routing=True), clock=FixedClock(NOW),
    )
    await engine.start()
    try:
        yield engine
    finally:
        await engine.shutdown()


async def replay(path: Path) -> None:
    originals = {}  # Test double for a scope-aware host journal kept outside Brain Core.

    async def deliver(brain, event, words, kind="statement", cues=None):
        result = await brain.record_assistant_reply(
            scope_id=SCOPE, reply_id=event, reply_text=words, memory_cues=cues,
        )
        assert result["accepted"]
        source_id = f"out.{event}"
        originals[SCOPE, source_id] = words
        await brain.record_memory_source(SCOPE, source=MemorySource(
            source_id=source_id, channel="reply", event_id=event, delivery_id=f"receipt.{event}",
            observer_id="writer", author_id="writer", kind=kind, occurred_at=NOW,
        ))

    async with session(path) as brain:
        # Identical transport IDs on opposite channels must not mix up the speakers.
        await brain.ingest_message(scope_id=SCOPE, event_id="meeting", user_input="Привет!")
        originals[SCOPE, "in.meeting"] = "Привет!"
        await brain.record_memory_source(SCOPE, source=MemorySource(
            source_id="in.meeting", channel="observation", event_id="meeting", kind="reported",
            observer_id="writer", author_id="reader", occurred_at=NOW,
        ))
        # Several incoming messages still leave the agent's first reply open.
        await brain.ingest_message(scope_id=SCOPE, event_id="where", user_input="Уже в Марселе?")
        await deliver(brain, "meeting", "Наконец-то.")
        await deliver(brain, "novel", "В моём рассказе в чашке был лимон.", kind="fiction", cues=["cup"])
        await deliver(brain, "book", "Завтра я прочитаю тебе главу своей книги.")
        readings = (await brain.memory_source(SCOPE, source_id="out.book"))["interpretations"]
        assert {"prospective", "episodic", "autobiographical"} <= {item["zone"] for item in readings}
        assert not (await brain.memory_source(SCOPE, source_id="out.book"))["intentions"]
        await brain.remember_intention(
            SCOPE, intention_id="read", reply_id="book", topic="book", target=CHAPTER, not_before_tick=40,
        )
        for i in range(32):
            event = f"turn{i}"
            await brain.ingest_message(scope_id=SCOPE, event_id=event, user_input="Продолжим.")
            await brain.record_memory_source(SCOPE, source=MemorySource(
                source_id=f"in.{event}", channel="observation", event_id=event, kind="reported",
                observer_id="writer", author_id="reader", occurred_at=NOW,
            ))
        await brain.run_sleep_consolidation(SCOPE)

    async with session(path) as brain:
        for event, question, expected, author in (
            ("one", "Помнишь своё первое слово?", "out.meeting", "writer"),
            ("two", "А какое было моё первое слово?", "in.meeting", "reader"),
        ):
            response = await brain.ingest_message(scope_id=SCOPE, event_id=event, user_input=question)
            (item,) = response["memory"]["working"]
            assert item["source_id"] == expected and item["origin"]["author_id"] == author
            assert "Наконец-то" not in str(item)
            print(f'{author}: {originals[SCOPE, item["source_id"]]}')
        # Removing the host original must never make the journal invent a quotation.
        del originals[SCOPE, "out.meeting"]
        lookup = await brain.memory_source(SCOPE, source_id="out.meeting")
        assert originals.get((SCOPE, lookup["source"]["source_id"])) is None
        assert "Наконец-то" not in str(lookup)
        view = await brain.recall_memory(SCOPE, probe=[LEMON], tick=39)
        (story,) = view["working"]
        assert "creative" in story["zones"] and story["origin"]["kind"] == "fiction"
        assert not {"semantic", "procedural", "prospective"}.intersection(story["zones"])
        assert view["probe"]["status"] == "unknown"
        print("lemon: fiction, claim unknown")
        assert not (await brain.recall_memory(SCOPE, tick=39))["working"]
        ready = await brain.recall_memory(SCOPE, tick=40, probe=[CHAPTER])
        (plan,) = ready["working"]
        assert plan["source_id"] == "out.book" and plan["zone"] == "prospective"
        assert plan["origin"]["author_id"] == "writer" and ready["probe"]["status"] == "unknown"
        print("chapter: ready at tick 40, completion unknown")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(replay(Path(tmp) / "routing.db"))
