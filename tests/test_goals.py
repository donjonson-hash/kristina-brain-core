"""Exercise the public goal lifecycle across stores, observations and competing workers."""

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from kristina_brain import BrainEngine, FixedClock
from kristina_brain.expectations import ExpectationConflict
from kristina_brain.postgres_store import create_state_store


@asynccontextmanager
async def session(db: str | Path) -> AsyncIterator[BrainEngine]:
    brain = BrainEngine(create_state_store(db), clock=FixedClock(datetime(2026, 1, 1, tzinfo=UTC)))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def event(brain: BrainEngine, scope: str, name: str) -> str:
    update = await brain.ingest_message(scope_id=scope, user_input="Simulation update", event_id=name)
    assert update["event_applied"]
    return name


async def learn(brain: BrainEngine, scope: str, signal: str, outcome: str = "occurred") -> None:
    start = await event(brain, scope, f"start-{signal}")
    await brain.open_expectation(scope, expectation_id=signal, key=signal, source_event_id=start)
    end = await event(brain, scope, f"end-{signal}")
    await brain.resolve_expectation(scope, expectation_id=signal, outcome_event_id=end, outcome=outcome)


def option(metric: str = "stock", **overrides: Any) -> dict[str, Any]:
    return {
        "metric": metric,
        "keys": [metric],
        "level": 0,
        "value": 2.0,
        "deadline": 12,
        "actions": [{"name": "supply", "cost": 1.0, "limit": 1}],
        **overrides,
    }


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_one_command_across_workers_and_restarts(backend: str, tmp_path: Path) -> None:
    if backend == "postgres" and not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    db = tmp_path / "shared.db" if backend == "sqlite" else os.environ["TEST_DATABASE_URL"]
    scope = f"npc:p:{uuid4().hex}"
    async with session(db) as brain:
        await learn(brain, scope, "stock")
        plan = await brain.consider_goals(
            scope, event_id=await event(brain, scope, "plan"), tick=2, opportunities=[option()]
        )
        assert plan["command"] is None and plan["active"]["evidence"] == ["end-stock"]
        goal_id = plan["active"]["goal_id"]
        # An ordinary write to expectation memory must preserve an existing goal.
        await learn(brain, scope, "unrelated")

    async with session(db) as first, session(db) as second:
        ready = await event(first, scope, "ready")
        replies = await asyncio.gather(
            *(
                worker.claim_goal(scope, goal_id=goal_id, event_id=ready, tick=3, opportunities=[option()])
                for worker in (first, second)
            )
        )
        assert sum(r["applied"] for r in replies) == 1
        (command,) = [r["command"] for r in replies if r["command"]]
        cmd = command["command_id"]
        receipt = await event(first, scope, "receipt")
        with pytest.raises(ExpectationConflict):
            await second.claim_goal(scope, goal_id=goal_id, event_id=receipt, tick=4, opportunities=[option()])
        for worker, expected in ((first, True), (second, False)):
            ack = await worker.record_goal_step(scope, command_id=cmd, event_id=receipt, executed=True)
            assert ack["applied"] == expected and ack["active"]["phase"] == "observing"

    async with session(db) as brain:
        check = await event(brain, scope, "check")
        with pytest.raises(ExpectationConflict):
            await brain.claim_goal(scope, goal_id=goal_id, event_id=check, tick=4, opportunities=[option()])
        with pytest.raises(ExpectationConflict):
            await brain.consider_goals(
                scope, event_id=check, tick=4, opportunities=[option(level=1)], effect_command_id="wrong-step"
            )
        unchanged = await brain.consider_goals(scope, event_id=check, tick=4, opportunities=[option()])
        assert unchanged["reason"] == "effect_unconfirmed" and not unchanged["command"]
        result = await brain.consider_goals(
            scope, event_id=await event(brain, scope, "someone-else"), tick=5, opportunities=[option(level=1)]
        )
        assert result["status"] == "satisfied" and result["active"] is None


async def test_goal_revision_is_not_authority_to_execute_a_different_objective(tmp_path: Path) -> None:
    scope = "npc:one"
    async with session(tmp_path / "rank.db") as brain:
        await learn(brain, scope, "stock")
        await learn(brain, scope, "shelter")
        facts = [option("stock"), option("shelter")]
        seen = await event(brain, scope, "choose")
        best = await brain.consider_goals(scope, event_id=seen, tick=4, opportunities=facts)
        assert best["active"]["metric"] == "shelter"
        replay = await brain.consider_goals(scope, event_id=seen, tick=4, opportunities=facts[::-1])
        assert not replay["applied"] and replay["active"] == best["active"]
        old = best["active"]["goal_id"]
        fresh = await event(brain, scope, "new-values")
        with pytest.raises(ExpectationConflict):
            await brain.claim_goal(scope, event_id=fresh, goal_id=old, tick=3, opportunities=facts)
        revised = await brain.claim_goal(
            scope, event_id=fresh, goal_id=old, tick=5, opportunities=[option(value=4), option("shelter")]
        )
        assert revised["status"] == "revised" and not revised["command"]
        assert revised["active"]["metric"] == "stock" and revised["history"][-1]["replaces"] == old
        new = revised["active"]["goal_id"]
        blocked = await event(brain, scope, "blocked")
        with pytest.raises(ExpectationConflict):
            await brain.claim_goal(scope, event_id=blocked, goal_id=old, tick=6, opportunities=facts)
        paused = await brain.claim_goal(
            scope, event_id=blocked, goal_id=new, tick=6, opportunities=[option(actions=[])]
        )
        assert paused["status"] == "paused" and not paused["command"]
        late = await brain.claim_goal(
            scope, event_id=await event(brain, scope, "late"), goal_id=new, tick=12, opportunities=facts
        )
        assert late["status"] == "expired" and not late["command"] and not late["active"]


async def test_no_invented_goal_or_evidence_and_no_retry_after_erasure(tmp_path: Path) -> None:
    scope = "npc:two"
    async with session(tmp_path / "reset.db") as brain:
        await learn(brain, scope, "pending", "unknown")
        await learn(brain, scope, "closed", "withdrawn")
        await learn(brain, scope, "negative", "did_not_occur")
        seen = await event(brain, scope, "choose")
        for invalid in (option(target=1), option(value=float("nan")), option(keys=["a", "a"]), option(level=True)):
            with pytest.raises(ValueError):
                await brain.consider_goals(scope, event_id=seen, tick=1, opportunities=[invalid])
        choices = [option(name, value=100) for name in ("pending", "closed", "negative", "absent")]
        result = await brain.consider_goals(scope, event_id=seen, tick=1, opportunities=choices)
        assert result["status"] == "waiting" and not result["active"]
        await learn(brain, scope, "stock")
        plan = await event(brain, scope, "plan")
        chosen = await brain.consider_goals(scope, event_id=plan, tick=2, opportunities=[option()])
        assert chosen["active"] and (await brain.clear_expectations(scope))["applied"]
        retry = await brain.consider_goals(scope, event_id=plan, tick=2, opportunities=[option()])
        assert not retry["applied"] and not retry["command"]
        assert await brain.goals(scope) == {"active": None, "history": []}
        with pytest.raises(ExpectationConflict):
            await brain.claim_goal(
                scope, goal_id=chosen["active"]["goal_id"], event_id=plan, tick=2, opportunities=[option()]
            )


async def test_declined_step_can_retry_but_unverified_effect_cannot(tmp_path: Path) -> None:
    scope = "npc:three"
    async with session(tmp_path / "retry.db") as brain:
        await learn(brain, scope, "stock")
        plan = await brain.consider_goals(
            scope, event_id=await event(brain, scope, "start"), tick=1, opportunities=[option()]
        )
        ids = set()
        for tick, executed in [(2, False), (3, True)]:
            sent = await brain.claim_goal(
                scope,
                goal_id=plan["active"]["goal_id"],
                event_id=await event(brain, scope, f"try-{tick}"),
                tick=tick,
                opportunities=[option()],
            )
            cmd = sent["command"]["command_id"]
            assert cmd not in ids
            ids.add(cmd)
            await brain.record_goal_step(
                scope, command_id=cmd, event_id=await event(brain, scope, f"done-{tick}"), executed=executed
            )
        result = await brain.consider_goals(
            scope, event_id=await event(brain, scope, "demand-gone"), tick=4, opportunities=[option(value=0)]
        )
        assert result["status"] == "cancelled" and not result["active"] and not result["command"]
