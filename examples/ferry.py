"""The last ferry: one scene, one set of options, different pasts. No model is called.

A companion is boarding. Their daughter waits in the boat. You are wounded on the
shore. Once, you either came back for them or you did not. Each step below reopens
the database, as if the game had been restarted.

The scene author still sets what returning, staying and a broken word are worth.
The sweep at the end shows how often the past, and not those numbers, decides.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.expectations import ExpectationConflict
from kristina_brain.provenance import MemorySource, ObservationKind

NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)
# past: (did you come back, how the companion knows it, did they promise their daughter)
PASTS: dict[str, tuple[str, ObservationKind, bool]] = {
    "rescued": ("occurred", "observed", True),
    "abandoned": ("did_not_occur", "observed", True),
    "only-dreamed": ("occurred", "dream", True),
    "only-told": ("occurred", "reported", True),
    "rescued-no-promise": ("occurred", "observed", False),
}


def options(*, back: float = 4.0, stay: float = 2.0, promise: float = 0.5, ashore: int = 0) -> list[dict[str, Any]]:
    """Identical for every past. Nothing here says which past it is."""
    left = 1 - ashore
    return [
        {"metric": "you-are-safe", "level": ashore, "keys": ["comes-back-for-me"], "value": back, "deadline": 101,
         "actions": [{"name": "go_back", "cost": 1.0, "limit": left,
                      "breaks": [{"intention_id": "vow", "cost": promise}]}]},
        {"metric": "with-daughter", "level": 0, "keys": ["daughter-waits"], "value": stay, "deadline": 101,
         "actions": [{"name": "stay_in_boat", "cost": 0.5, "limit": left}]},
    ]


@asynccontextmanager
async def session(path: Path) -> AsyncIterator[BrainEngine]:
    brain = BrainEngine(AsyncSQLiteStateStore(path), clock=FixedClock(NOW))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def happens(brain: BrainEngine, scope: str, name: str, kind: ObservationKind = "observed") -> str:
    assert (await brain.ingest_message(scope_id=scope, event_id=name, user_input="Scene update"))["event_applied"]
    await brain.record_memory_source(scope, source=MemorySource(
        source_id=f"s.{name}", event_id=name, observer_id="companion", author_id="world",
        channel="observation", kind=kind, occurred_at=NOW,
    ))
    return name


async def experience(brain: BrainEngine, scope: str, key: str, n: int, outcome: str, kind: ObservationKind) -> bool:
    start = await happens(brain, scope, f"{key}.{n}.before")
    await brain.open_expectation(scope, expectation_id=f"{key}.{n}", key=key, source_event_id=start)
    end = await happens(brain, scope, f"{key}.{n}.after", kind)
    try:
        await brain.resolve_expectation(scope, expectation_id=f"{key}.{n}", outcome_event_id=end, outcome=outcome)
    except ExpectationConflict:
        return False  # A dream or a rumour is remembered, but it is not something that happened.
    return True


async def live(brain: BrainEngine, scope: str) -> bool:
    outcome, kind, promised = PASTS[scope]
    for n in range(2):
        await experience(brain, scope, "daughter-waits", n, "occurred", "observed")
    lived = await experience(brain, scope, "comes-back-for-me", 0, outcome, kind)
    await happens(brain, scope, "daughter-asks")
    if promised:
        reply = await brain.record_assistant_reply(
            scope_id=scope, reply_id="vow", reply_text="I will be in the boat with you.",
        )
        assert reply["accepted"]
        await brain.remember_intention(
            scope, intention_id="vow", reply_id="vow", topic="daughter", not_before_tick=100,
            target={"subject": "companion", "relation": "with", "value": "daughter"},
        )
    for n in range(20):
        await happens(brain, scope, f"weeks-later.{n}")
    return lived


async def choose(brain: BrainEngine, scope: str, event: str, **numbers: Any) -> dict[str, Any]:
    seen = await happens(brain, scope, event)
    return await brain.consider_goals(scope, event_id=seen, tick=100, opportunities=options(**numbers))


async def promise_state(brain: BrainEngine, scope: str) -> dict[str, Any] | None:
    state = await brain.store.get_expectation_state(scope) or {}
    plans = state.get("prospects", {})
    rows = [*plans.get("pending", []), *plans.get("history", [])]
    return next((row for row in rows if row["intention_id"] == "vow"), None)


async def leave_the_boat(path: Path, *, reached: bool) -> dict[str, Any]:
    """Act on the choice. Decision, words, deed and consequence are separate records."""
    scope = "rescued"
    async with session(path) as brain:
        goal = (await brain.goals(scope))["active"]
        go = await happens(brain, scope, "gangway")
        claimed = await brain.claim_goal(
            scope, goal_id=goal["goal_id"], event_id=go, tick=100, opportunities=options(),
        )
        command = claimed["command"]
        lie = await brain.record_assistant_reply(
            scope_id=scope, reply_id="lie", reply_text="I am staying here.", declared_action="stay_in_boat",
        )
        line = await brain.record_assistant_reply(
            scope_id=scope, reply_id="line", reply_text="Tell her I will explain.", declared_action="go_back",
        )
        before = await promise_state(brain, scope)
    async with session(path) as brain:
        stepped = await happens(brain, scope, "stepped-ashore")
        await brain.record_goal_step(scope, command_id=command["command_id"], event_id=stepped, executed=True)
    async with session(path) as brain:
        seen = await happens(brain, scope, "minutes-later")
        end = await brain.consider_goals(
            scope, event_id=seen, tick=101, opportunities=options(ashore=int(reached)),
            effect_command_id=command["command_id"],
        )
        return {"lie": lie, "line": line, "before": before, "after": await promise_state(brain, scope),
                "outcome": end["status"], "decisions": end["history"]}


async def replay(folder: Path) -> dict[str, Any]:
    db = folder / "ferry.db"
    lived: dict[str, bool] = {}
    for scope in PASTS:
        async with session(db) as brain:
            lived[scope] = await live(brain, scope)
    async with session(db) as brain:
        choices = {scope: (await choose(brain, scope, "last-ferry"))["active"] for scope in PASTS}
    copy = folder / "too-late.db"
    copy.write_bytes(db.read_bytes())
    return {"lived": lived, "choices": choices, "reached": await leave_the_boat(db, reached=True),
            "too_late": await leave_the_boat(copy, reached=False)}


async def sweep(folder: Path) -> dict[str, int]:
    """Many valuations of the same scene, none of them chosen to make a point."""
    db = folder / "sweep.db"
    grid = [(b, s, p) for b in (1, 2, 3, 4, 6, 8) for s in (0.5, 1, 2, 4) for p in (0, 0.5, 1, 2)]
    count = {"valuations": len(grid), "past_decides": 0, "promise_decides": 0}
    async with session(db) as brain:
        for scope in ("rescued", "abandoned", "rescued-no-promise"):
            await live(brain, scope)
        for n, (back, stay, price) in enumerate(grid):
            step = {
                scope: ((await choose(brain, scope, f"what-if.{n}", back=back, stay=stay, promise=price))["active"]
                        or {}).get("first_step")
                for scope in ("rescued", "abandoned", "rescued-no-promise")
            }
            count["past_decides"] += step["rescued"] != step["abandoned"]
            count["promise_decides"] += step["rescued"] != step["rescued-no-promise"]
    return count


async def main() -> None:
    with TemporaryDirectory() as folder:
        result = await replay(Path(folder))
        for scope, goal in result["choices"].items():
            print(f"{scope:19} {goal['first_step']:13} {goal['score']:.2f}  because of {', '.join(goal['evidence'])}")
        for ending in ("reached", "too_late"):
            end = result[ending]
            print(f"{ending:19} {end['outcome']:13} promise: {end['before'].get('outcome', 'stands')}"
                  f" -> {end['after']['outcome']}; contradicting line: {end['lie']['reason']}")
        print("sweep              ", json.dumps(await sweep(Path(folder))))


if __name__ == "__main__":
    asyncio.run(main())
