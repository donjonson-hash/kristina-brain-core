"""A live decline in a temporary store, and unresolved internal priorities. No transport."""
import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_priority import PROFILE, SCOPE, history

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.appraisal import Appraisal


async def silence(path, *, minutes=275, later=None, enabled=True, commit=True):
    profile = replace(PROFILE, memory_criteria=True, memory_pause=enabled, proactive_threshold=0.34)
    clock = FixedClock(datetime(2026, 1, 10, 9, tzinfo=UTC))
    brain = BrainEngine(AsyncSQLiteStateStore(path), profile=profile, clock=clock)
    rows = []
    await brain.start()
    try:
        async def observe(key, text, rating):
            emotion = "warmth" if rating > 0 else "frustration" if rating < 0 else "neutral"
            await brain.ingest_message(
                scope_id=SCOPE, event_id=key, user_input=text, memory_cues=["reading"],
                explicit_appraisal=Appraisal(emotion, abs(rating) or 0.5, text, "keep", "reading", ""),
            )
            await brain.record_memory_source(SCOPE, source=MemorySource(
                observer_id="writer", author_id="reader", channel="observation", event_id=key,
                source_id=key, kind="confirmed", occurred_at=clock.now_utc(),
            ))

        async def tick(**kwargs):
            schedule = await brain.store.get_proactive_schedule(SCOPE)
            packet = await brain.heartbeat_tick(SCOPE, **kwargs)
            assert "reservation_id" not in packet
            assert await brain.store.get_proactive_schedule(SCOPE) == schedule
            reading = packet["memory"]["reappraisal"]
            rows.append({"at": clock.now_utc().isoformat(), "contact": packet["effective_decision"],
                         "can_reserve": kwargs.get("commit_proactive_send", False),
                         "control": reading["control"], "without": reading.get("without"),
                         "priority": packet["memory"].get("priority")})

        await observe("book", "Мы отменили вечернее чтение.", -1.0)
        clock.advance(minutes=minutes)
        await tick(memory_cues=["reading"], commit_proactive_send=commit)
        if later:
            if later == "absent":
                clock.advance(hours=25)
            else:
                clock.advance(minutes=10)
                subject = "утреннее" if later == "other" else "вечернее"
                await observe("change", f"Мы перенесли {subject} чтение.", {"negative": -0.8, "neutral": 0}.get(later, 0.8))
                clock.advance(hours=1)
            await tick()
        assert not await brain.intentions.list_for_scope(SCOPE)
        return rows
    finally:
        await brain.shutdown()


async def replay(folder):
    results = {}
    for name, opts in {
        "return_warm": {"later": "positive"}, "return_cold": {"later": "negative"},
        "return_neutral": {"later": "neutral"},
        "another_topic": {"later": "other"}, "no_return": {"later": "absent"},
        "night": {"minutes": 875}, "uncertain": {"minutes": 305}, "space": {"minutes": 245},
        "non_reserving": {"commit": False}, "disabled": {"enabled": False},
    }.items():
        results[name] = await silence(folder / f"{name}.db", **opts)

    def receipt(name, index=0):
        return results[name][index]["priority"]["pause"]["silence"]

    for name in ("return_warm", "return_cold", "another_topic", "no_return"):
        first = results[name][0]
        assert first["control"] == "message" and first["without"] == {"book": "proceed"}
        assert first["contact"] == results["disabled"][0]["contact"]
        assert receipt(name)["status"] == "declined" and receipt(name, 1)["alternative"] == "unknown"
    for name, value in (("return_warm", 0.8), ("return_cold", -0.8), ("return_neutral", None)):
        assert receipt(name, 1)["status"] == "topic_returned" and receipt(name, 1)["appraisal"] == value
    assert receipt("no_return", 1)["status"] == receipt("another_topic", 1)["status"] == "unknown"
    assert receipt("night")["status"] == "blocked" and receipt("uncertain")["status"] == "undecided"
    assert receipt("space")["status"] == "no_proposal"
    assert results["non_reserving"][0]["priority"] is results["disabled"][0]["priority"] is None

    for name, pair, expected in (
        ("clarified", (0.9, 0.1), "clarified"), ("narrowed", (0.6, -1.0), "narrowed"),
        ("still_open", (0.5, 0.5), "still_open"), ("one_sided", (0.9, None), None),
    ):
        rows = await history(folder / f"{name}.db", 0.8, 0.8, criteria=True, pause=True,
                             outcomes=[("перенесли", pair)])
        results[name] = rows
        assert rows[2]["priority"]["status"] == "unresolved"
        assert rows[2]["priority"] == rows[3]["priority"] and rows[-2]["priority"] == rows[-1]["priority"]
        report = rows[-1]["priority"]
        assert report["criteria"]["last_outcome"] is None
        wait = report["pause"]["attention"]
        assert (wait["last"] or {}).get("status") == expected
        assert sum(wait["counts"].values()) == int(expected is not None)
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), indent=2, ensure_ascii=False))
