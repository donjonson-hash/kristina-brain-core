"""Offline replay. The caller supplies only delivered text, then a reader's question."""
from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.authoring import Meaning, recall_authorship
from kristina_brain.reading_change import ReadingChange

AUTHOR = "writer"
SCOPE = "offline"
START = datetime(2026, 12, 18, tzinfo=UTC)


@dataclass(frozen=True)
class Replay:
    kinds: tuple[str, ...]
    bases: tuple[int | None, ...]
    indexed: tuple[bool, ...]
    status: str
    first_index: int | None = None
    edit_index: int | None = None
    quotation: str | None = None
    meaning_index: int | None = None
    previous_index: int | None = None
    meaning_quote: str | None = None
    previous_quote: str | None = None
    latest_confidence: str | None = None
    previous_confidence: str | None = None
    experience_index: int | None = None
    experience_quote: str | None = None


async def replay(lines: list[str], question: str, *, infer_reading_change: bool = False) -> Replay:
    """One isolated relationship. No prior labels, work IDs, editor events or expected answer."""
    journal: dict[MemorySource, str] = {}
    indices: dict[str, int] = {}
    kinds: list[str] = []
    bases: list[int | None] = []
    indexed: list[bool] = []

    def engine(path: Path) -> BrainEngine:
        return BrainEngine(AsyncSQLiteStateStore(path), clock=FixedClock(START),
                           profile=replace(DEFAULT_PROFILE, memory_routing=True))

    async def say(text: str) -> MemorySource:
        key = hashlib.sha256(str(len(journal)).encode()).hexdigest()
        accepted = await brain.record_assistant_reply(
            scope_id=SCOPE, reply_id=key, reply_text=text, infer_authorship=True,
            infer_reading_change=infer_reading_change,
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
                entry, = await brain.store.find_memory_entries(SCOPE, (), source_ids=[source.source_id], limit=1)
                note = next((n for n in entry["interpretations"] if n["zone"] == "creative"), None)
                kinds.append(note["meaning_id"].removeprefix("authorship.v1.") if note else "other")
                basis = note.get("basis_source_id") if note else None
                bases.append(indices[basis] if basis else None)
                # A thematic link alone does not make a reading retrievable.
                prefix = {"edit": "@edited.", "rethink": "@meaning."}.get(kinds[-1])
                cue = prefix + basis if prefix and basis else "@authorship.opening" if kinds[-1] == "create" else None
                indexed.append(bool(cue and cue in entry["cues"]))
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
            result = await recall_authorship(brain, SCOPE, observer_id=AUTHOR, question=question)
            if before != await brain.store.get_expectation_state(SCOPE):
                raise RuntimeError("The read changed memory")
            events = (tuple(kinds), tuple(bases), tuple(indexed))
            if result.status != "candidate" or not result.first:
                return Replay(*events, result.status)
            # Receipt, observer, role, event and timestamp all participate in the journal key.
            experience = result.experience if isinstance(result, ReadingChange) else None
            prior = result.previous if isinstance(result, Meaning) else None
            target = result.latest if isinstance(result, Meaning) else result.edit
            if target is None or not all(journal.get(src) for src in (result.via, prior, experience) if src):
                return Replay(*events, "stale")
            first, later = journal.get(result.first), journal.get(target)
            if not first or not later or not await result.is_current(brain, SCOPE):
                return Replay(*events, "stale")
            if max(len(first), len(later), len(journal[prior]) if prior else 0) > 240:
                return Replay(*events, "oversize")
            if isinstance(result, Meaning):
                return Replay(
                    *events, "candidate", indices[result.first.source_id], quotation=first,
                    meaning_index=indices[target.source_id], previous_index=indices[prior.source_id] if prior else None,
                    meaning_quote=later, previous_quote=journal[prior] if prior else None,
                    latest_confidence=result.latest_confidence, previous_confidence=result.previous_confidence,
                    experience_index=indices[experience.source_id] if experience else None,
                    experience_quote=journal[experience] if experience else None,
                )
            return Replay(*events, "candidate", indices[result.first.source_id], indices[target.source_id], first)
        finally:
            await brain.shutdown()


if __name__ == "__main__":
    story = [
        "Я написала рассказ «Ключ». На столе две чашки.",
        "Я переписала рассказ «Ключ». На столе теперь двенадцать чашек.",
        "Мне снилось, что в рассказе «Ключ» чашки ожили.",
        "Помню, в первом варианте «Ключ» у меня было двадцать три чашки.",
        "Теперь я понимаю рассказ «Ключ» иначе. Он о том, как перестать быть гостьей.",
    ]
    for prompt in ("Сколько чашек было в первой версии рассказа «Ключ»?", "Что для тебя значит рассказ «Ключ»?"):
        print(asyncio.run(replay(story, prompt)))
