"""What an NPC knows, what remains open, and which action the knowledge supports."""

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

PLACE = {"subject": "party", "relation": "at", "value": "house"}
VISITOR = {"subject": "door-1", "relation": "visitor", "value": "pilot"}
ALIAS = {"subject": "pilot", "relation": "alias", "value": "name-7"}
EMPTY = {"facts": [], "leads": [], "aliases": {}}


@asynccontextmanager
async def session(db: str | Path) -> AsyncIterator[BrainEngine]:
    brain = BrainEngine(create_state_store(db), clock=FixedClock(datetime(2026, 1, 1, tzinfo=UTC)))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def event(brain: BrainEngine, scope: str, name: str) -> str:
    update = await brain.ingest_message(
        scope_id=scope, user_input="unstructured text", event_id=name, affect_scope="one-character"
    )
    assert update["event_applied"]
    return name


def delivery(*requires: Any) -> list[dict[str, Any]]:
    return [
        {
            "metric": "delivered",
            "level": 0,
            "keys": ["requested"],
            "value": 2,
            "deadline": 70,
            "actions": [{"name": "deliver", "cost": 1, "limit": 1, "requires": list(requires)}],
        }
    ]


async def learn(brain: BrainEngine, scope: str) -> None:
    start = await event(brain, scope, "request")
    await brain.open_expectation(scope, expectation_id="order", key="requested", source_event_id=start)
    end = await event(brain, scope, "receipt")
    await brain.resolve_expectation(scope, expectation_id="order", outcome="occurred", outcome_event_id=end)


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_different_witnesses_keep_roles_and_namesakes_after_restart(tmp_path: Path, backend: str) -> None:
    if backend == "postgres" and not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    db = tmp_path / "witness.db" if backend == "sqlite" else os.environ["TEST_DATABASE_URL"]
    scope = f"npc:inn:{uuid4().hex}"
    night = [
        PLACE,
        ALIAS,
        {**ALIAS, "subject": "medic"},
        {"subject": "greeting", "relation": "actor", "value": "host"},
        {"subject": "greeting", "relation": "recipient", "value": "traveller"},
    ]
    async with session(db) as brain:
        await learn(brain, scope)
        await event(brain, scope, "night")
        await brain.observe_scene(scope, event_id="night", source="observed", facts=night)
        for source in ("reported", "hypothesis", "dream"):
            await event(brain, scope, source)
            await brain.observe_scene(
                scope,
                event_id=source,
                source=source,
                facts=[VISITOR, {**PLACE, "value": "hotel"}, {**night[-1], "value": "self"}],
            )
        for n in range(25):
            await event(brain, scope, f"weather-{n}")
        await event(brain, scope + ":other", "night")

    async with session(db) as brain:
        view = await brain.scene_memory(scope)
        assert await brain.scene_memory(scope + ":other") == EMPTY
        assert view["aliases"] == {"name-7": ["medic", "pilot"]}
        assert {(r["subject"], r["relation"], r["value"]) for r in view["facts"]} == {
            (r["subject"], r["relation"], r["value"]) for r in night
        }
        assert len(view["leads"]) == 9
        assert {r["event_id"] for r in view["facts"]} == {"night"}
        assert "unstructured text" not in str(view)
        approved = delivery(PLACE, VISITOR)
        ask = await event(brain, scope, "dawn")
        for invalid in [delivery(ALIAS), delivery(), delivery(PLACE, PLACE), delivery({**PLACE, "value": None})]:
            with pytest.raises(ValueError):
                await brain.consider_goals(scope, event_id=ask, tick=30, opportunities=invalid)
        undecided = await brain.consider_goals(scope, event_id=ask, tick=30, opportunities=approved)
        assert undecided["status"] == "waiting" and undecided["active"] is None
        answer = await event(brain, scope, "badge")
        fixed = await brain.observe_scene(scope, event_id=answer, source="confirmed", facts=[VISITOR])
        assert len(fixed["leads"]) == 6 and all(r["relation"] != "visitor" for r in fixed["leads"])
        planned = await brain.consider_goals(scope, event_id=answer, tick=31, opportunities=approved)
        assert planned["active"]["scene_evidence"] == ["badge", "night"]
        assert planned["active"]["evidence"] == ["receipt"]
        assert (await brain.expectations(scope))["beliefs"]["requested"]["positive"] == 1


async def test_parallel_batch_retries_explicit_correction_and_erasure(tmp_path: Path) -> None:
    db, scope = tmp_path / "race.db", "npc:host"
    async with session(db) as first, session(db) as second:
        start = await event(first, scope, "evening")
        results = await asyncio.gather(
            first.observe_scene(scope, event_id=start, source="observed", facts=[PLACE, VISITOR]),
            second.observe_scene(scope, event_id=start, source="observed", facts=[VISITOR, PLACE]),
        )
        assert sum(result["applied"] for result in results) == 1
        with pytest.raises(ExpectationConflict):
            await second.observe_scene(scope, event_id=start, source="dream", facts=[PLACE])
        dawn = await event(second, scope, "dawn")
        moved = {**PLACE, "value": "pier"}
        for invalid in (moved, {**moved, "replaces": "wrong-event"}):
            with pytest.raises(ExpectationConflict):
                await second.observe_scene(scope, event_id=dawn, source="observed", facts=[ALIAS, invalid])
        assert (await first.scene_memory(scope))["aliases"] == {}
        correction = [{**moved, "replaces": start}]
        with pytest.raises(ValueError):
            await second.observe_scene(scope, event_id=dawn, source="hypothesis", facts=correction)
        await first.observe_scene(scope, event_id=dawn, source="confirmed", facts=correction)
        assert {r["value"] for r in (await second.scene_memory(scope))["facts"]} == {"pier", "pilot"}
        assert (await second.clear_expectations(scope))["applied"]
        assert not (await first.clear_expectations(scope))["applied"]
        await first.record_assistant_reply(scope_id=scope, reply_id="late", reply_text="Good morning.")
        with pytest.raises(ExpectationConflict):
            await first.observe_scene(scope, event_id=dawn, source="confirmed", facts=[PLACE])
        assert await second.scene_memory(scope) == EMPTY
        fresh = await event(second, scope, "new")
        assert (await second.observe_scene(scope, event_id=fresh, source="observed", facts=[PLACE]))["applied"]


async def test_paused_goal_rechecks_identity_before_a_single_command(tmp_path: Path) -> None:
    db, scope = tmp_path / "pause.db", "npc:courier"
    async with session(db) as brain:
        await learn(brain, scope)
        plan = await event(brain, scope, "check-in")
        await brain.observe_scene(scope, event_id=plan, source="observed", facts=[VISITOR, PLACE])
        decision = await brain.consider_goals(scope, event_id=plan, tick=1, opportunities=delivery(VISITOR, PLACE))
        goal_id = decision["active"]["goal_id"]
        doubt = await event(brain, scope, "withdrawn")
        await brain.observe_scene(
            scope, event_id=doubt, source="confirmed", facts=[{**VISITOR, "value": None, "replaces": plan}]
        )
        paused = await brain.claim_goal(
            scope, goal_id=goal_id, event_id=doubt, tick=2, opportunities=delivery(PLACE, VISITOR)
        )
        assert (paused["status"], paused["reason"], paused["command"]) == ("paused", "scene_unconfirmed", None)
        for i in range(25):
            await event(brain, scope, f"pass-{i}")

    async with session(db) as brain:
        identity = await event(brain, scope, "verified")
        await brain.observe_scene(scope, event_id=identity, source="confirmed", facts=[VISITOR])
        resumed = await brain.consider_goals(scope, event_id=identity, tick=28, opportunities=delivery(PLACE, VISITOR))
        assert resumed["active"]["goal_id"] == goal_id and resumed["status"] == "planned"
        # A correction arrives between plan and claim. Even though the metric, method and
        # target are unchanged, switching recipients must not spend the old approval.
        update = await event(brain, scope, "correction")
        other = {**VISITOR, "value": "medic"}
        await brain.observe_scene(scope, event_id=update, source="confirmed", facts=[{**other, "replaces": identity}])
        revised = await brain.claim_goal(
            scope, goal_id=goal_id, event_id=update, tick=29, opportunities=delivery(PLACE, other)
        )
        assert revised["status"] == "revised" and revised["command"] is None
        new_id = revised["active"]["goal_id"]
        fresh = await event(brain, scope, "fresh")
        with pytest.raises(ExpectationConflict):
            await brain.claim_goal(
                scope, goal_id=goal_id, event_id=fresh, tick=30, opportunities=delivery(PLACE, other)
            )
        claim = await brain.claim_goal(
            scope, goal_id=new_id, event_id=fresh, tick=30, opportunities=delivery(PLACE, other)
        )
        assert claim["command"]["scene_evidence"] == ["check-in", "correction"]
        retry = await brain.claim_goal(
            scope, goal_id=new_id, event_id=fresh, tick=30, opportunities=delivery(other, PLACE)
        )
        assert not retry["applied"] and retry["command"] is None
        with pytest.raises(ExpectationConflict):
            await brain.observe_scene(scope, event_id=fresh, source="confirmed", facts=[ALIAS])


@pytest.mark.parametrize("already_saved", [True, False])
async def test_legacy_dialogue_reply_cannot_revive_a_cleared_observation(tmp_path: Path, already_saved: bool) -> None:
    scope = "npc:old-save"
    async with session(tmp_path / "legacy.db") as brain:
        # On 1.15 the user and assistant shared a revision counter.
        await brain.store.save_dialogue_state(scope, {"last_user_event_id": "old", "revision": 3})
        if already_saved:
            await brain.observe_scene(scope, event_id="old", source="observed", facts=[PLACE])
        assert (await brain.clear_expectations(scope))["applied"]
        reply = await brain.record_assistant_reply(scope_id=scope, reply_id="reply", reply_text="Welcome.")
        assert reply["accepted"]
        with pytest.raises(ExpectationConflict):
            await brain.observe_scene(scope, event_id="old", source="observed", facts=[PLACE])
        assert await brain.scene_memory(scope) == EMPTY
        assert not (await brain.clear_expectations(scope))["applied"]
        fresh = await event(brain, scope, "after-upgrade")
        assert (await brain.observe_scene(scope, event_id=fresh, source="observed", facts=[PLACE]))["applied"]
