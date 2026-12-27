"""Compare isolated copies with identical incoming events. No manual revision or delivery."""
import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.appraisal import Appraisal

SCOPE = "writer:reader"
FIRST = "Мы отменили вечернее чтение."
UPDATE = "На самом деле мы не отменили вечернее чтение, а перенесли его в другой зал."


async def run(path, *, enabled=True, update=UPDATE, threshold=0.35):
    clock = FixedClock(datetime(2026, 1, 10, 9, tzinfo=UTC))
    profile = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, memory_coordinator=True,
                      memory_reappraisal=True, memory_reflection=enabled, proactive_threshold=threshold)
    brain = BrainEngine(AsyncSQLiteStateStore(path), profile=profile, clock=clock)
    await brain.start()
    try:
        for event, text, reaction in (("book", FIRST, "frustration"), ("news", update, "neutral")):
            await brain.ingest_message(
                scope_id=SCOPE, event_id=event, user_input=text, memory_cues=["reading", "evening"],
                explicit_appraisal=Appraisal(reaction, 0.5, text, "keep", "reading", ""),
            )
            result = await brain.record_memory_source(SCOPE, source=MemorySource(
                observer_id="writer", author_id="reader", channel="observation", event_id=event,
                source_id="src." + event, kind="confirmed", occurred_at=clock.now_utc(),
            ))
            clock.advance(minutes=5)
        clock.advance(hours=5)
        origin = await brain.memory_source(SCOPE, source_id="src.book")
        packet = await brain.preview_proactive(SCOPE, memory_cues=["reading", "evening"], variants=[
            {"name": "early"}, {"name": "later", "hours_ahead": 3},
            {"name": "night", "hours_ahead": 10}, {"name": "next_day", "hours_ahead": 24},
        ])
        return {
            "reflection": result.get("reflection"),
            "ratings": [n["valence"] for n in origin["interpretations"] if n["zone"] == "emotional"],
            "source": origin["source"],
            "variants": {v["name"]: {"decision": v["effective_decision"], **v["memory"]["reappraisal"]}
                         for v in packet["variants"]},
        }
    finally:
        await brain.shutdown()


async def replay(directory):
    conditions = {
        "off": {"enabled": False},
        "correction": {},
        "restatement": {"update": "На самом деле мы отменили вечернее чтение."},
        "different_event": {"update": "На самом деле мы не отменили утреннее чтение."},
        "default_threshold": {"threshold": DEFAULT_PROFILE.proactive_threshold},
    }
    cases = {name: await run(directory / (name + ".db"), **options) for name, options in conditions.items()}
    off, on = cases["off"], cases["correction"]
    assert off["source"] == on["source"] and on["ratings"] == [-0.5, -0.25]
    assert off["variants"]["later"]["choice"] == "reflect"
    assert on["variants"]["later"]["choice"] == "proceed"
    assert cases["restatement"]["reflection"]["status"] == "keep"
    assert cases["different_event"]["reflection"]["status"] == "defer"
    assert all(c["variants"]["night"]["decision"]["action"] == "none" for c in cases.values())
    assert all(v["decision"]["action"] == "none" for v in cases["default_threshold"]["variants"].values())
    return cases


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), indent=2))
