"""Offline replay. The caller supplies only delivered text, then a reader's question."""
from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.authoring import recall_opening

AUTHOR = "writer"
SCOPE = "offline"
START = datetime(2026, 12, 18, tzinfo=UTC)


@dataclass(frozen=True)
class Replay:
    kinds: tuple[str, ...]
    bases: tuple[int | None, ...]
    status: str
    first_index: int | None = None
    edit_index: int | None = None
    quotation: str | None = None


async def replay(lines: list[str], question: str) -> Replay:
    """One isolated relationship. No prior labels, work IDs, editor events or expected answer."""
    journal: dict[MemorySource, str] = {}
    indices: dict[str, int] = {}
    kinds: list[str] = []
    bases: list[int | None] = []

    def engine(path: Path) -> BrainEngine:
        return BrainEngine(AsyncSQLiteStateStore(path), clock=FixedClock(START),
                           profile=replace(DEFAULT_PROFILE, memory_routing=True))

    async def say(text: str) -> MemorySource:
        key = hashlib.sha256(str(len(journal)).encode()).hexdigest()
        accepted = await brain.record_assistant_reply(
            scope_id=SCOPE, reply_id=key, reply_text=text, infer_authorship=True,
        )
        if not accepted["accepted"]:
            raise RuntimeError(accepted["reason"])
        source = MemorySource(
            source_id=key, event_id=key, observer_id=AUTHOR, author_id=AUTHOR, channel="reply",
            kind="statement", delivery_id=f"ok.{key}", occurred_at=START + timedelta(minutes=len(journal)),
        )
        journal[source] = text
        await brain.record_memory_source(SCOPE, source=source)
        return source

    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "brain.db"
        brain = engine(db)
        await brain.start()
        try:
            for index, text in enumerate(lines):
                source = await say(text)
                entry = await brain.memory_source(SCOPE, source_id=source.source_id)
                note = next((n for n in entry["interpretations"] if n["zone"] == "creative"), None)
                kinds.append(note["meaning_id"].removeprefix("authorship.v1.") if note else "other")
                basis = note.get("basis_source_id") if note else None
                bases.append(indices[basis] if basis else None)
                indices[source.source_id] = index
            # All candidate texts fall outside the recent dialog window before the question.
            for turn in range(16):
                await brain.ingest_message(scope_id=SCOPE, event_id=f"input.{turn}", user_input="Слушаю.")
                await say("Хорошо.")
            await brain.run_sleep_consolidation(SCOPE)
        finally:
            await brain.shutdown()

        brain = engine(db)
        await brain.start()
        try:
            before = await brain.store.get_expectation_state(SCOPE)
            result = await recall_opening(brain, SCOPE, observer_id=AUTHOR, question=question)
            if before != await brain.store.get_expectation_state(SCOPE):
                raise RuntimeError("The read changed memory")
            events = (tuple(kinds), tuple(bases))
            if result.status != "candidate" or not result.first or not result.edit:
                return Replay(*events, result.status)
            # Receipt, observer, role, event and timestamp all participate in the journal key.
            first, edit = journal.get(result.first), journal.get(result.edit)
            if result.via and not journal.get(result.via):
                return Replay(*events, "stale")
            if not first or not edit or not await result.is_current(brain, SCOPE):
                return Replay(*events, "stale")
            if len(first) > 240:
                return Replay(*events, "oversize")
            return Replay(*events, "candidate", indices[result.first.source_id], indices[result.edit.source_id], first)
        finally:
            await brain.shutdown()


if __name__ == "__main__":
    print(asyncio.run(replay([
        "Я написала рассказ «Ключ». На столе две чашки.",
        "Я переписала рассказ «Ключ». На столе теперь двенадцать чашек.",
        "Мне снилось, что в рассказе «Ключ» чашки ожили.",
        "Помню, в первом варианте «Ключ» у меня было двадцать три чашки.",
        "Теперь я понимаю рассказ «Ключ» иначе. Он о том, как перестать быть гостьей.",
    ], "Сколько чашек было в первой версии рассказа «Ключ»?")))
