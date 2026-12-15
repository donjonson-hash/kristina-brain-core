"""Run python examples/memory_replay.py with the local core installed.

Two observers receive the same dream and 36 identical later observations.
Only the second witnessed the lounge visit. No model or network is needed.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock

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
async def session(path: Path) -> AsyncIterator[BrainEngine]:
    clock = FixedClock(datetime(2026, 1, 1, 12, tzinfo=UTC))
    brain = BrainEngine(AsyncSQLiteStateStore(path), clock=clock)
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


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(replay(Path(tmp) / "memory.db"))
