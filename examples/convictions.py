"""Replay delivered prose, consolidate, restart and discover without a supplied belief."""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.convictions import discover_convictions

START = datetime(2026, 12, 19, tzinfo=UTC)


async def replay(events: list[str]) -> list[dict[str, Any]]:
    journal: dict[MemorySource, int] = {}
    scope = "offline"

    def engine(path: Path) -> BrainEngine:
        return BrainEngine(AsyncSQLiteStateStore(path), profile=replace(DEFAULT_PROFILE, memory_routing=True),
                           clock=FixedClock(START))

    async def say(line: str) -> None:
        i = len(journal) + 1
        key = f"line{i}"
        delivered = await brain.record_assistant_reply(
            scope_id=scope, reply_id=key, reply_text=line, infer_convictions=True,
        )
        if not delivered["accepted"]:
            raise RuntimeError(delivered["reason"])
        source = MemorySource(
            source_id=key, event_id=key, channel="reply", observer_id="writer", author_id="writer",
            kind="statement", occurred_at=START + timedelta(minutes=i), delivery_id=f"receipt.{key}",
        )
        await brain.record_memory_source(scope, source=source)
        journal[source] = i

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "beliefs.db"
        brain = engine(path)
        await brain.start()
        try:
            for event in events:
                await say(event)
            for i in range(16):
                await brain.ingest_message(scope_id=scope, event_id=f"neutral{i}", user_input="Слушаю.")
                await say("Хорошо.")
            await brain.run_sleep_consolidation(scope)
        finally:
            await brain.shutdown()

        brain = engine(path)
        await brain.start()
        try:
            before = await brain.store.get_expectation_state(scope)
            report = await discover_convictions(brain, scope, observer_id="writer")
            if not await report.is_current(brain, scope) or before != await brain.store.get_expectation_state(scope):
                raise RuntimeError("Incomplete or stale replay")
            return [
                dict(
                    state=item.state, current=journal[item.current] if item.current else None,
                    steps=[dict(source=journal[g.statement], episode=journal[g.experience] if g.experience else None,
                                side=g.side, state=g.state) for g in item.history],
                )
                for item in report.items
            ]
        finally:
            await brain.shutdown()


def score(case: dict[str, Any], items: list[dict[str, Any]]) -> str:
    if len(items) > 1:
        return "split"
    state = items[0]["state"] if items else "insufficient"
    if state != case["expected"]:
        return "wrong" if state != "insufficient" else "miss"
    steps = items[0]["steps"] if items else []
    for side, key in (("affirm", "support"), ("deny", "counter")):
        if [g["source"] for g in steps if g["side"] == side] != case[key]:
            return "evidence"
    return "match"


async def main() -> None:
    path = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-19-convictions.json"
    counts: Counter[str] = Counter()
    for case in json.loads(path.read_text(encoding="utf-8")):
        result = await replay(case["events"])
        outcome = score(case, result)
        if result != case["actual"] or outcome != case["score"]:
            raise AssertionError(case["id"])
        counts[outcome] += 1
    print(dict(counts))


if __name__ == "__main__":
    asyncio.run(main())
