"""Run python examples/goal_roles.py with the local core installed.

Three roles, three pairs of histories each. Only the synthetic world changes.
Kristina's private notebook stores a local reference. Nothing is sent.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock


@dataclass
class World:
    notebook: list[str] = field(default_factory=list)
    goods_location: str = "market"
    distance: int = 560

    def execute(self, action: str, command_id: str) -> None:
        if action == "draft_note":
            self.notebook.append(command_id)
        elif action == "move_inside":
            self.goods_location = "storeroom"
        elif action == "create_distance":
            self.distance += 100
        else:
            raise ValueError(action)

    def level(self, metric: str) -> int:
        observed = {
            "private_note_ready": bool(self.notebook),
            "goods_sheltered": self.goods_location == "storeroom",
            "recovery_window": self.distance >= 640,  # This scenario's chosen spacing threshold.
        }
        return int(observed[metric])


class Role(NamedTuple):
    name: str
    signal: str
    metric: str
    action: str

    def scene(self, world: World) -> list[dict[str, Any]]:
        action = {"name": self.action, "cost": 1.0, "limit": 1}
        facts = {"metric": self.metric, "level": world.level(self.metric), "keys": [self.signal]}
        return [{**facts, "value": 2.0, "deadline": 18, "actions": [action]}]


ROLES = (
    Role("kristina", "explicit_interest", "private_note_ready", "draft_note"),
    Role("bran", "partner_absent", "goods_sheltered", "move_inside"),
    Role("onyx", "recovery_interrupted", "recovery_window", "create_distance"),
)
# Each digit is a confirmed outcome of the role's signal. Silence is never a zero.
# The two histories face identical choices. The first should lead to initiative.
PAIRS = (("11", "00"), ("101", "010"), ("00111", "11000"))


@asynccontextmanager
async def session(path: Path) -> AsyncIterator[BrainEngine]:
    clock = FixedClock(datetime(2026, 1, 1, 12, tzinfo=UTC))
    brain = BrainEngine(AsyncSQLiteStateStore(path), clock=clock)
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def event(brain: BrainEngine, scope: str, name: str) -> str:
    result = await brain.ingest_message(scope_id=scope, event_id=name, user_input="Scene update")
    assert result["event_applied"]
    return name


async def replay(path: Path) -> None:
    cases = {
        f"demo:{role.name}:{pair}:{side}": (role, history, side == 0)
        for role in ROLES
        for pair, histories in enumerate(PAIRS)
        for side, history in enumerate(histories)
    }
    async with session(path) as brain:
        for scope, (role, history, _) in cases.items():
            for i, observed in enumerate(history):
                await brain.open_expectation(
                    scope,
                    expectation_id=f"trial-{i}",
                    key=role.signal,
                    source_event_id=await event(brain, scope, f"start-{i}"),
                )
                await brain.resolve_expectation(
                    scope,
                    expectation_id=f"trial-{i}",
                    outcome_event_id=await event(brain, scope, f"result-{i}"),
                    outcome="occurred" if observed == "1" else "did_not_occur",
                )
            for i in range(25):
                await event(brain, scope, f"unrelated-{i}")

    async with session(path) as brain:
        for scope, (role, history, expected) in cases.items():
            choice = await brain.consider_goals(
                scope, event_id=await event(brain, scope, "scene"), tick=8, opportunities=role.scene(World())
            )
            assert choice["command"] is None
            assert (choice["active"] is not None) == expected
            if expected:
                assert set(choice["active"]["evidence"]) == {f"result-{i}" for i in range(len(history))}
            else:
                assert choice["reason"] == "no_supported_gain"

    # Reopen SQLite. The simulation reads the stored goal and offers only current facts.
    async with session(path) as brain:
        for scope, (role, _, expected) in cases.items():
            goal = (await brain.goals(scope))["active"]
            assert (goal is not None) == expected
            if goal:
                assert goal["metric"] == role.metric and goal["target"] == 1 and goal["evidence"]
                world = World()
                step = await brain.claim_goal(
                    scope,
                    goal_id=goal["goal_id"],
                    event_id=await event(brain, scope, "ready"),
                    tick=9,
                    opportunities=role.scene(world),
                )
                command = step["command"]
                assert step["applied"] and command["action"] == goal["first_step"]
                # Simulate the actual step, then inspect the world separately from its receipt.
                world.execute(command["action"], command["command_id"])
                receipt = await brain.record_goal_step(
                    scope,
                    command_id=command["command_id"],
                    event_id=await event(brain, scope, "receipt"),
                    executed=True,
                )
                assert receipt["active"] is not None
                result = await brain.consider_goals(
                    scope,
                    event_id=await event(brain, scope, "inspection"),
                    tick=10,
                    opportunities=role.scene(world),
                    effect_command_id=command["command_id"],
                )
                assert result["status"] == "fulfilled" and result["active"] is None

            await brain.clear_expectations(scope)
            control = await brain.consider_goals(
                scope, event_id=await event(brain, scope, "control"), tick=8, opportunities=role.scene(World())
            )
            assert control["active"] is None and control["command"] is None

    for role in ROLES:
        print(f"{role.name}: {len(PAIRS)} pairs, {role.action} or wait. All wait after erasure.")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(replay(Path(tmp) / "roles.db"))
