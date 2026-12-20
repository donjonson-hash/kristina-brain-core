"""Offline authoring example. Explicit edit events and delivery receipts come from the host."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from kristina_brain import (
    DEFAULT_PROFILE,
    AsyncSQLiteStateStore,
    BrainEngine,
    FixedClock,
    MemorySource,
    WorkRevision,
)


@dataclass(frozen=True)
class Quote:
    status: Literal["quote", "visible", "unavailable", "stale"]
    text: str | None = None


async def before_edits(
    brain: BrainEngine, scope: str, *, observer_id: str, work_id: str,
    resolve: Callable[[MemorySource], tuple[str, bool] | None],
) -> Quote:
    """For a question already bound to a specific work, verify both host rows.

    resolve authenticates ownership, role, receipt and exact bytes and reports visibility.
    The host must also bind the current question and recheck its journal before use.
    """
    view = await brain.work_versions(scope, observer_id=observer_id, work_id=work_id)
    if view.status == "stale":
        return Quote("stale")
    if not view.first or not view.latest or view.first == view.latest:
        return Quote("unavailable")
    first, current = resolve(view.first.source), resolve(view.latest.source)
    if not first or not current or not first[0].strip() or not current[0].strip():
        return Quote("stale")
    if not await view.is_current(brain, scope):
        return Quote("stale")
    if first[1]:
        return Quote("visible")
    if len(first[0]) > 240:
        return Quote("unavailable")
    return Quote("quote", first[0])


async def demo(path: Path) -> Quote:
    now = datetime(2026, 12, 18, tzinfo=UTC)
    scope, author, work = "pair", "writer", "essay"
    journal: dict[MemorySource, str] = {}

    def engine() -> BrainEngine:
        return BrainEngine(AsyncSQLiteStateStore(path), clock=FixedClock(now),
                           profile=replace(DEFAULT_PROFILE, memory_routing=True))

    async def delivered(text: str, link: WorkRevision | None = None, *, dream: bool = False) -> None:
        sid = f"s{len(journal)}"
        turn = await brain.record_assistant_reply(scope_id=scope, reply_id=sid, reply_text=text)
        assert turn["accepted"]
        source = MemorySource(
            source_id=sid, observer_id=author, author_id=author, channel="reply", event_id=sid,
            kind="dream" if dream else "statement", delivery_id=f"delivered.{sid}", occurred_at=now,
        )
        journal[source] = text  # Simulated delivery. No network or external journal.
        await brain.record_memory_source(scope, source=source, work_revision=link)

    brain = engine()
    await brain.start()
    try:
        await delivered("Там было две чашки.", WorkRevision(work_id=work, previous=None))
        # The editor remembers which version was opened. Do not refresh this pointer at save time.
        opened = await brain.work_versions(scope, observer_id=author, work_id=work)
        assert opened.latest
        for _ in range(24):
            await delivered("Продолжим.")
        await delivered("Теперь их двенадцать.", WorkRevision(work_id=work, previous=opened.latest.ref))
        await delivered("Мне снились двенадцать чашек.", dream=True)
        await delivered("По-моему, в самом начале их было двадцать три.")  # No authoring event.
        await brain.run_sleep_consolidation(scope)
    finally:
        await brain.shutdown()
    recent = set(list(journal)[-20:])
    brain = engine()
    await brain.start()
    try:
        return await before_edits(
            brain, scope, observer_id=author, work_id=work,
            resolve=lambda source: (journal[source], source in recent) if source in journal else None,
        )
    finally:
        await brain.shutdown()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(asyncio.run(demo(Path(folder) / "story.db")))
