"""A proactive preview may describe a send but must never perform a live tick."""

import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import patch
from uuid import uuid4

import pytest
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import BrainEngine, FixedClock, MemorySource, create_state_store

NOON = datetime(2026, 12, 19, 12, tzinfo=UTC)
PROFILE = replace(KRISTINA_FIXTURE, timezone="UTC", proactive_threshold=0.05)


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "preview.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


@asynccontextmanager
async def session(database, profile=PROFILE):
    brain = BrainEngine(create_state_store(database), profile=profile, clock=FixedClock(NOON))
    await brain.start()
    try:
        yield brain
    finally:
        await brain.shutdown()


async def snapshot(store, scope):
    return {
        "fast": await store.load_fast_state(scope),
        "modes": await store.load_modes(scope),
        "energy": await store.get_homeostasis_state(scope),
        "graph": await store.load_neural_graph(scope),
        "governor": await store.get_governor_state(scope),
        "schedule": await store.get_proactive_schedule(scope),
        "contact": await store.get_proactive_contact(scope),
        "learning": await store.get_learning_state(scope),
        "dialogue": await store.get_dialogue_state(scope),
        "memory": await store.get_expectation_state(scope),
        "world": await store.get_world_anchor(scope),
        "character": await store.get_scope_character(scope),
        "intentions": await store.list_intentions(scope),
    }


async def test_cold_preview_matches_live_decision_without_consuming_the_send(database):
    pair = uuid4().hex
    async with session(database) as brain:
        before = await snapshot(brain.store, pair)
        with (
            patch.object(brain, "heartbeat_tick", side_effect=AssertionError("live tick")),
            patch.object(brain.store, "insert_shadow_telemetry_once", side_effect=AssertionError("live telemetry")),
        ):
            preview = await brain.preview_proactive(pair)
        assert preview["scope_id"] == pair and preview["preview"] is True
        assert datetime.fromisoformat(preview["as_of"]) == NOON
        (choice,) = preview["variants"]
        assert choice["effective_decision"]["action"] == "message"
        assert "reservation_id" not in preview and "reservation_id" not in choice
        assert await snapshot(brain.store, pair) == before

        live = await brain.heartbeat_tick(pair, commit_proactive_send=True)
        assert live["effective_decision"] == choice["effective_decision"]
        assert live["reservation_id"] and (await brain.store.get_proactive_schedule(pair)).proactive_count_24h == 1


async def test_alternatives_do_not_inherit_time_policy_or_state_from_one_another(database):
    pair = uuid4().hex
    variants = [
        {"name": "night", "hours_ahead": 12},
        {"name": "strict", "proactive_threshold": 1.0, "enable_slow_modes_in_decisions": True},
        {"name": "now"},
    ]
    async with session(database) as brain:
        first = await brain.preview_proactive(pair, variants=variants)
        other = await brain.preview_proactive(pair, variants=variants[::-1])
        decisions = {v["name"]: v["effective_decision"] for v in first["variants"]}
        assert decisions == {v["name"]: v["effective_decision"] for v in other["variants"]}
        assert decisions["night"]["reason"] == "quiet_hours"
        assert decisions["strict"]["action"] == "none"
        assert decisions["strict"]["policy_mode"] == "slow_modes_enabled"
        assert decisions["now"]["action"] == "message"
        assert brain.clock.now_utc() == NOON
        assert (await brain.heartbeat_tick(pair))["effective_decision"] == decisions["now"]


async def test_shared_game_night_leaves_contact_timeout_and_sleep_for_real_heartbeat(database):
    pair, soul = uuid4().hex, uuid4().hex
    profile = replace(
        PROFILE, clock="game", adaptive_learning=True, learning_reply_window_hours=4,
        memory_routing=True, neural_gates_in_decisions=True,
    )
    async with session(database, profile) as brain:
        await brain.ingest_message(scope_id=pair, affect_scope=soul, event_id="e1", user_input="Hello", game_hour=12)
        await brain.record_memory_source(pair, source=MemorySource(
            source_id="record1", event_id="e1", channel="observation", kind="observed",
            observer_id="writer", author_id="visitor", occurred_at=NOON,
        ))
        await brain.record_external_proactive(pair, delivery_id="sent", affect_scope=soul)
        brain.clock.advance(hours=5)
        relationship = await snapshot(brain.store, pair)
        shared = await snapshot(brain.store, soul)
        assert shared["fast"]["game_clock"]["hour"] == 12 and relationship["contact"].outcome is None
        with (
            patch.object(brain, "run_sleep_consolidation", side_effect=AssertionError("live sleep")) as sleep,
            patch.object(brain.store, "commit_learning_state", side_effect=AssertionError("live reward")) as reward,
        ):
            result = await brain.preview_proactive(pair, affect_scope=soul, game_hour=23)
            sleep.assert_not_awaited()
            reward.assert_not_awaited()
        assert result["variants"][0]["effective_decision"]["reason"] == "quiet_hours"
        assert await snapshot(brain.store, pair) == relationship
        assert await snapshot(brain.store, soul) == shared

    async with session(database, profile) as restarted:
        restarted.clock.advance(hours=5)
        live = await restarted.heartbeat_tick(pair, affect_scope=soul, game_hour=23)
        assert live["learning"]["outcome"]["outcome"] == "no_reply_in_window"
        assert live["learning"]["auto_sleep"]["outcomes_used"] == 0
        assert (await restarted.store.get_proactive_contact(pair)).outcome == "ignored"


async def test_preview_honours_persisted_shared_governor_pause(database):
    pair, soul = uuid4().hex, uuid4().hex
    profile = replace(PROFILE, governor_in_decisions=True, governor_axes=("attachment",))
    async with session(database, profile) as writer:
        await writer.apply_drift_event(pair, {"attachment": 0.70}, affect_scope=soul)

    async with session(database, profile) as brain:
        before = await snapshot(brain.store, soul)
        preview = await brain.preview_proactive(pair, affect_scope=soul)
        decision = preview["variants"][0]["effective_decision"]
        assert decision["reason"] == "governor_pause" and decision["action"] == "none"
        assert await snapshot(brain.store, soul) == before
        assert (await brain.heartbeat_tick(pair, affect_scope=soul))["effective_decision"] == decision


async def test_one_frame_for_all_horizons_and_consistent_game_time(database):
    pair = uuid4().hex
    profile = replace(
        PROFILE, clock="game", game_day_minutes=120, adaptive_learning=True,
        neural_gates_in_decisions=True, homeostasis_in_decisions=True, governor_in_decisions=True,
        governor_axes=("attachment",),
    )
    async with session(database, profile) as brain:
        await brain.ingest_message(scope_id=pair, event_id="hello", user_input="Hello", game_hour=12)
        with (
            patch.object(brain.store, "load_fast_state", wraps=brain.store.load_fast_state) as fast,
            patch.object(brain.store, "load_modes", wraps=brain.store.load_modes) as modes,
            patch.object(brain.store, "load_neural_graph", wraps=brain.store.load_neural_graph) as graph,
            patch.object(brain.clock, "now_utc", wraps=brain.clock.now_utc) as now,
        ):
            result = await brain.preview_proactive(
                pair, game_hour=12, variants=[{"name": str(i), "hours_ahead": i} for i in range(16)],
            )
            now.assert_called_once()
            for read in (fast, modes, graph):
                read.assert_awaited_once()
        decisions = [v["effective_decision"] for v in result["variants"]]
        assert result["variants"][1]["silence_reason"] == "quiet_hours"
        assert decisions[1]["action"] == "none" and decisions[2]["action"] == "message"
        brain.clock.advance(hours=2)
        assert (await brain.heartbeat_tick(pair))["effective_decision"] == decisions[2]
