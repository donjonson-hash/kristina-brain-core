"""Try one concrete phrase after consolidation, a restart and a break in the chain."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import (
    DEFAULT_PROFILE,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemoryInterpretation,
    MemorySource,
)
from kristina_brain.detail_recall import recall_episode

START = datetime(2026, 12, 18, tzinfo=UTC)
SCOPE = "fair"
QUESTION = "А помнишь ту улитку с изюмом?"
LINES = (
    "На ярмарке я купила улитку с изюмом. Продавец дал мне синюю салфетку.",
    "На синей салфетке я записала мелодию и спрятала её в зелёную тетрадь.",
    "Зелёную тетрадь я отнесла хормейстеру. Впервые решилась показать ему свою музыку.",
)


def engine(path: Path) -> BrainEngine:
    return BrainEngine(
        AsyncSQLiteStateStore(path), clock=FixedClock(START), profile=replace(DEFAULT_PROFILE, memory_routing=True),
    )


async def replay() -> None:
    journal: dict[MemorySource, str] = {}
    revisions: dict[str, int] = {}
    with TemporaryDirectory() as temp:
        database = Path(temp) / "fair.db"
        brain = engine(database)
        await brain.start()
        try:
            for i, text in enumerate(LINES + ("Слушаю.",) * 16):
                if i >= len(LINES):
                    await brain.ingest_message(scope_id=SCOPE, event_id=f"input.{i}", user_input="Хорошо.")
                key = f"turn.{i}"
                turn = await brain.record_assistant_reply(
                    scope_id=SCOPE, reply_id=key, reply_text=text, infer_episode=True,
                )
                if not turn["accepted"]:
                    raise RuntimeError(turn["reason"])
                source = MemorySource(
                    source_id=key, event_id=key, author_id="writer", observer_id="writer", channel="reply",
                    occurred_at=START + timedelta(minutes=i), kind="statement", delivery_id=f"receipt.{i}",
                )
                row = await brain.record_memory_source(SCOPE, source=source)
                journal[source] = text
                revisions[key] = row["source"]["revision"]
            await brain.run_sleep_consolidation(SCOPE)
        finally:
            await brain.shutdown()

        brain = engine(database)
        await brain.start()
        try:
            view = await recall_episode(brain, SCOPE, observer_id="writer", question=QUESTION)
            texts = tuple(journal[source] for source in view.sources)
            if not await view.is_current(brain, SCOPE) or texts != LINES:
                raise RuntimeError(view.status)
            print(QUESTION, *texts, sep="\n")
            middle = view.sources[1].source_id
            await brain.interpret_memory(SCOPE, interpretation=MemoryInterpretation(
                source_id=middle, source_revision=revisions[middle], interpretation_id="withdraw",
                zone="associative", meaning_id=None, expected_version=1,
            ))
            current = await recall_episode(brain, SCOPE, observer_id="writer", question=QUESTION)
            remaining = tuple(journal[source] for source in current.sources)
            if await view.is_current(brain, SCOPE) or not await current.is_current(brain, SCOPE) or remaining != LINES[:1]:
                raise RuntimeError(current.status)
            print("После отзыва связи", *remaining, sep="\n")
        finally:
            await brain.shutdown()


if __name__ == "__main__":
    asyncio.run(replay())
