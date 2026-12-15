"""Run python examples/memory_replay.py with the local core installed.

Two observers receive the same dream and 36 identical later observations.
Only the second witnessed the lounge visit. A second comparison checks
whether an intention resurfaces on a heartbeat. No model or network is needed.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, PersonaProfile

CAFE = [
    {"subject": "visit-2", "relation": "place", "value": "cafe"},
    {"subject": "visit-2", "relation": "companion", "value": "guest-7"},
]
LOUNGE = [
    {"subject": "visit-1", "relation": "place", "value": "lounge"},
    {"subject": "visit-1", "relation": "companion", "value": "guest-7"},
]
TOUCH = {"subject": "visit-1", "relation": "touch", "value": "guest-7"}
CAFE_CUES = ["two-cups"]
DREAM_CUES = [*CAFE_CUES, "cup-ring"]
SCOPES = ("npc:guide:world-a", "npc:guide:world-b")


@asynccontextmanager
async def session(path: Path, clock: FixedClock | None = None) -> AsyncIterator[BrainEngine]:
    brain = BrainEngine(
        AsyncSQLiteStateStore(path), clock=clock or FixedClock(datetime(2026, 1, 1, 12, tzinfo=UTC)),
        profile=PersonaProfile(persona_id="observer", display_name="Observer", memory_neurons=True),
    )
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def observe(
    brain: BrainEngine, scope: str, event: str, facts: list[dict[str, str]], *, cues: list[str] | None = None
) -> None:
    result = await brain.ingest_message(scope_id=scope, event_id=event, user_input="Scene update")
    assert result["event_applied"]
    saved = await brain.observe_scene(
        scope, event_id=event, source="observed", facts=facts, cues=cues, episode_id=event
    )
    assert saved["applied"]


async def replay(path: Path) -> None:
    async with session(path) as brain:
        await observe(brain, SCOPES[1], "lounge", LOUNGE)
        for scope in SCOPES:
            await observe(brain, scope, "cafe", CAFE, cues=CAFE_CUES)
            reply = await brain.record_assistant_reply(
                scope_id=scope, reply_id="dream-1", reply_text="Two cups in warm light.", is_proactive=True
            )
            assert reply["accepted"]
            dream = await brain.record_dream(scope, reply_id="dream-1", facts=[*LOUNGE, TOUCH], cues=DREAM_CUES)
            assert dream["applied"]
            await brain.run_sleep_consolidation(scope)
            for i in range(36):
                update = {"subject": f"patrol-{i}", "relation": "place", "value": "courtyard"}
                await observe(brain, scope, f"patrol-{i}", [update])

    async with session(path) as brain:
        print("After 36 identical observations and a SQLite restart")
        print(f"{'History':<22} {'Cafe':<10} {'Lounge':<10} Touch in lounge")
        for scope, label, expected in (
            (SCOPES[0], "Cafe + dream", ["verified", "unknown", "unknown"]),
            (SCOPES[1], "Lounge + cafe + dream", ["verified", "verified", "unknown"]),
            ("npc:guide:world-c", "Unrelated observer", ["unknown", "unknown", "unknown"]),
        ):
            # The ring cue retrieves a dream. It cannot verify any of the three claims.
            recall = await brain.recall_memory(scope, cues=["cup-ring"], limit=7)
            if scope in SCOPES:
                assert any(
                    row.get("source") == "dream" and row.get("event_id") == "dream-1"
                    for row in recall["working"]
                )
                assert any(
                    row.get("episode_id") == "cafe" and row["reason"] == "linked" and row["via"] == CAFE_CUES
                    for row in recall["working"]
                )
            else:
                assert not recall["working"]

            statuses = []
            for episode, probe in (("cafe", CAFE), ("lounge", LOUNGE), ("lounge", [TOUCH])):
                view = await brain.recall_memory(scope, cues=DREAM_CUES, probe=probe, episode_id=episode)
                statuses.append(view["probe"]["status"])
            assert statuses == expected, (scope, statuses)
            print(f"{label:<22} {statuses[0]:<10} {statuses[1]:<10} {statuses[2]}")


    await writer_replay(path)


async def writer_replay(path: Path) -> None:
    """Both writers have the same assignment and hear the same voice."""
    clock = FixedClock(datetime(2026, 1, 1, 22, tzinfo=UTC))
    morning = datetime(2026, 1, 2, 8, tzinfo=UTC)
    writers = ("writer:idea", "writer:control")
    draft = {"subject": "essay-2", "relation": "draft", "value": "written"}
    assignment = {"subject": "editor", "relation": "expects", "value": "cups"}
    async with session(path, clock) as brain:
        for scope in writers:
            await observe(brain, scope, "call", [
                {"subject": "meeting", "relation": "channel", "value": "phone"},
            ], cues=["voice"])
            await brain.ingest_message(scope_id=scope, event_id="editor", user_input="Assignment")
            await brain.observe_scene(scope, event_id="editor", source="confirmed", facts=[assignment])
            planning = scope == writers[0]
            reply = await brain.record_assistant_reply(
                scope_id=scope, reply_id="goodnight", pause_hours=14,
                reply_text="Tomorrow I will write about voice." if planning else "Good night.",
            )
            assert reply["accepted"]
            # The application supplies a structured annotation only in the first history.
            if planning:
                await brain.remember_intention(
                    scope, intention_id="essay", reply_id="goodnight", topic="voice",
                    not_before=morning, target=draft,
                )
            await brain.run_sleep_consolidation(scope)
            assert (await brain.heartbeat_tick(scope))["memory"]["attention"]["mode"] == "idle"

    print("Morning after restart, no incoming message")
    print(f"{'History':<22} {'Attention':<10} {'Draft':<10} External action")
    clock.set_utc(morning)
    async with session(path, clock) as brain:
        for scope in writers:
            tick = await brain.heartbeat_tick(scope)
            memory = tick["memory"]
            mode = memory["attention"]["mode"]
            status = (await brain.recall_memory(scope, probe=[draft]))["probe"]["status"]
            action = tick["effective_decision"]["action"]
            assert mode == ("revisit" if scope == writers[0] else "idle")
            assert any(row["event_id"] == "editor" for row in memory["working"])
            assert any(row["event_id"] == "call" for row in memory["working"]) == (scope == writers[0])
            assert status == "unknown" and action == "none"
            print(f"{scope:<22} {mode:<10} {status:<10} {action}")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(replay(Path(tmp) / "memory.db"))
