"""How one quiet heartbeat changes a later decision. No delivery or generated response."""
import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import DEFAULT_PROFILE, AsyncSQLiteStateStore, BrainEngine, FixedClock, MemorySource
from kristina_brain.appraisal import Appraisal

SCOPE = "writer:reader"


async def run(path, *, enabled=True, threshold=0.35, same=False):
    clock = FixedClock(datetime(2026, 1, 10, 9, tzinfo=UTC))
    profile = replace(DEFAULT_PROFILE, timezone="UTC", memory_routing=True, memory_coordinator=True,
                      memory_reappraisal=True, memory_reflection=True, memory_revisit=enabled,
                      proactive_threshold=threshold)
    brain = BrainEngine(AsyncSQLiteStateStore(path), profile=profile, clock=clock)
    await brain.start()
    try:
        first = "Мы отменили вечернее чтение."
        second = first if same else "Мы не отменили вечернее чтение."
        for event, text, feeling in (("book", first, "frustration"), ("news", second, "neutral")):
            await brain.ingest_message(
                scope_id=SCOPE, event_id=event, user_input=text, memory_cues=["reading", "evening"],
                explicit_appraisal=Appraisal(feeling, 0.5, text, "keep", "reading", ""),
            )
            await brain.record_memory_source(SCOPE, source=MemorySource(
                observer_id="writer", author_id="reader", channel="observation", event_id=event,
                source_id="src." + event, kind="confirmed", occurred_at=clock.now_utc(),
            ))
            clock.advance(minutes=5)

        async def ratings():
            row = await brain.memory_source(SCOPE, source_id="src.book")
            return [n["valence"] for n in row["interpretations"] if n["zone"] == "emotional"]

        before = await ratings()
        clock.advance(hours=1)
        tick = await brain.heartbeat_tick(SCOPE)
        assert "reservation_id" not in tick
        after = await ratings()
        times = [{"name": name, "hours_ahead": hours}
                 for name, hours in (("early", 3), ("later", 6), ("night", 13), ("expired", 25))]
        clock.advance(hours=1)

        async def project(cues):
            packet = await brain.preview_proactive(SCOPE, variants=times, memory_cues=cues)
            return {v["name"]: {"decision": v["effective_decision"], **v["memory"]["reappraisal"]}
                    for v in packet["variants"]}

        free = await project(None)
        linked = await project(["reading"])
        assert after == await ratings()
        return {"before": before, "after": after, "rest": tick["memory"].get("revisit"),
                "free": free, "linked": linked}
    finally:
        await brain.shutdown()


async def replay(directory):
    cases = {"off": {"enabled": False}, "on": {}, "repeat": {"same": True},
             "default": {"threshold": DEFAULT_PROFILE.proactive_threshold}}
    results = {name: await run(directory / (name + ".db"), **opts) for name, opts in cases.items()}
    active, control = results["on"], results["off"]
    assert active["before"] == active["after"][:1] == control["after"] == [-0.5]
    assert active["after"][-1] == -0.25 and results["repeat"]["after"] == [-0.5]
    assert active["free"]["early"]["choice"] == "reflect"
    assert control["free"]["early"]["decision"]["action"] == "message"
    later = active["free"]["later"]
    assert later["prior_version"]["choice"] == control["linked"]["later"]["choice"] == "reflect"
    assert later["choice_changed_by_revision"] and later["choice"] == "proceed"
    assert active["free"]["night"]["decision"]["reason"] == "quiet_hours"
    assert active["free"]["expired"]["status"] == "no_cue"
    assert all(v["decision"]["action"] == "none" for v in results["default"]["free"].values())
    return results


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        print(json.dumps(asyncio.run(replay(Path(folder))), indent=2))
