"""Quietly form and reconsider a private wish. Temporary SQLite, no transport or model calls."""
import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.appraisal import Appraisal

SCOPE = "writer:reader"
PROFILE = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, memory_coordinator=True,
                  memory_reappraisal=True, memory_reflection=True, memory_revisit=True, memory_desire=True)


async def run(path, prior="none", *, identical=False, intensity=0.5, follow=False, enabled=True):
    clock = FixedClock(datetime(2026, 1, 10, 9, tzinfo=UTC))
    brain = BrainEngine(AsyncSQLiteStateStore(path), profile=replace(PROFILE, memory_desire=enabled), clock=clock)
    await brain.start()
    try:
        async def observe(name, text, reaction, level):
            await brain.ingest_message(
                scope_id=SCOPE, event_id=name, user_input=text, memory_cues=["reading"],
                explicit_appraisal=Appraisal(reaction, level, text, "keep", "reading", ""),
            )
            await brain.record_memory_source(SCOPE, source=MemorySource(
                observer_id="writer", author_id="reader", channel="observation", event_id=name,
                source_id="src." + name, kind="confirmed", occurred_at=clock.now_utc(),
            ))
            clock.advance(minutes=5)

        async def rest():
            clock.advance(hours=1)
            tick = await brain.heartbeat_tick(SCOPE)
            assert "reservation_id" not in tick
            return {"at": clock.now_utc().isoformat(), "desire": tick["memory"].get("desire"),
                    "contact": tick["effective_decision"]}

        related = prior not in ("none", "other")
        event = "Мы открыли вечернее чтение." if related else "Мы открыли утреннее чтение."
        reaction = "neutral" if prior == "none" else "warmth" if prior in ("positive", "other") else "frustration"
        await observe("earlier", event, reaction, {"mild": 0.1, "hesitant": 0.5}.get(prior, 0.8))
        original = "Мы отменили вечернее чтение."
        await observe("book", original, "frustration", intensity)
        await observe("news", original if identical else "Мы не отменили вечернее чтение.", "neutral", 0.5)
        rows = [await rest(), await rest(), await rest()]
        if follow:
            feeling, one, two = ("warmth", 0.95, 0.8) if prior == "hesitant" else ("frustration", 0.6, 1.0)
            await observe("new", "Мы перенесли вечернее чтение.", feeling, one)
            rows.append(await rest())
            await observe("last", "Мы закрыли вечернее чтение.", feeling, two)
            rows.append(await rest())
        assert not await brain.intentions.list_for_scope(SCOPE)
        return rows
    finally:
        await brain.shutdown()


async def replay(folder):
    cases = {
        "off": {"enabled": False}, "repeat": {"identical": True}, "weak": {"intensity": 0.1},
        "no_experience": {}, "other": {"prior": "other"}, "negative": {"prior": "negative"},
        "positive": {"prior": "positive", "follow": True}, "mild": {"prior": "mild"},
        "reopen": {"prior": "hesitant", "follow": True},
    }
    results = {key: await run(folder / (key + ".db"), **opts) for key, opts in cases.items()}
    assert all(row["contact"]["action"] == "none" for rows in results.values() for row in rows)
    assert all(row["desire"] is None for row in results["off"])
    assert [r["contact"] for r in results["off"]] == [r["contact"] for r in results["no_experience"]]
    for name in ("repeat", "weak"):
        assert results[name][0]["desire"]["status"] == "none"
    for name in ("no_experience", "other", "mild", "negative", "positive"):
        born, considered, repeated = (r["desire"] for r in results[name][:3])
        assert born["status"] == "wish" and born["intention"] is None
        assert considered["decision"] == repeated["decision"] and repeated["decision_count"] == 1
    assert results["other"][1]["desire"]["status"] == results["mild"][1]["desire"]["status"] == "wish"
    assert results["negative"][1]["desire"]["status"] == "release"
    positive = [r["desire"] for r in results["positive"]]
    assert positive[0]["strength"] == results["other"][0]["desire"]["strength"]
    assert [d["status"] for d in positive] == ["wish", "intend", "intend", "intend", "release"]
    assert positive[3]["decision"]["without_previous_choice"] == "wish"
    assert positive[4]["intention"] is None
    reopened = [r["desire"] for r in results["reopen"]]
    assert [d["status"] for d in reopened] == ["wish", "release", "release", "wish", "intend"]
    assert reopened[3]["decision"]["without_previous_choice"] == "intend"
    assert reopened[3]["intention"] is None and reopened[4]["intention"] is not None
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), indent=2))
