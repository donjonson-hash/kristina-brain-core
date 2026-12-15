"""A move is a confirmed change to one relationship, independent of the shared character."""
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock, PersonaProfile
from kristina_brain.expectations import ExpectationConflict

HOME = PersonaProfile(
    persona_id="writer", display_name="Writer", timezone="Europe/Stockholm", locale_city_label="Stockholm",
    night_hours=(23, 7), scene_clock=True,
)
ARRIVAL = {"subject": "pair", "relation": "place", "value": "island"}
NOW = datetime(2026, 12, 15, 18, 5, tzinfo=UTC)


async def test_shared_character_travels_without_moving_its_other_relationship(tmp_path: Path) -> None:
    clock = FixedClock(NOW)
    db = tmp_path / "travel.db"
    brain = BrainEngine(AsyncSQLiteStateStore(db), clock=clock, profile=HOME)
    await brain.start()
    try:
        await brain.ingest_message(scope_id="a", affect_scope="soul", event_id="go", user_input="Arrival")
        move = dict(event_id="go", source="confirmed", facts=[ARRIVAL], agent_timezone="Asia/Colombo")
        assert (await brain.observe_scene("a", **move))["applied"]
        assert not (await brain.observe_scene("a", **move))["applied"]
        with pytest.raises(ExpectationConflict):
            await brain.observe_scene("a", **{**move, "agent_timezone": "Asia/Tokyo"})
        night = await brain.heartbeat_tick("a", affect_scope="soul")
        assert night["silence_reason"] == "quiet_hours"
        assert "23:35" in night["fast_state_for_llm"]
        assert (await brain.profile_for("b", affect_scope="soul")) == HOME
        assert (await brain.profile_for("soul")) == HOME
        assert (await brain.heartbeat_tick("b", affect_scope="soul"))["silence_reason"] != "quiet_hours"
    finally:
        await brain.shutdown()

    clock.advance(hours=1)
    brain = BrainEngine(AsyncSQLiteStateStore(db), clock=clock, profile=HOME)
    await brain.start()
    try:
        profile = await brain.profile_for("a", affect_scope="soul")
        state = await brain.emotions.get_emotional_state("soul", profile=profile)
        assert state["local_now"].startswith("2026-12-16T00:35")
        assert datetime.fromisoformat(state["updated_at"]) == NOW
        await brain.ingest_message(scope_id="a", affect_scope="soul", event_id="return", user_input="Return")
        for ref in ("wrong", None):
            invalid = {**ARRIVAL, "value": "city"}
            if ref:
                invalid["replaces"] = ref
            with pytest.raises(ExpectationConflict):
                await brain.observe_scene("a", event_id="return", source="confirmed", facts=[invalid], agent_timezone="UTC")
        assert (await brain.profile_for("a")).timezone == "Asia/Colombo"
        await brain.observe_scene(
            "a", event_id="return", source="confirmed", facts=[{**ARRIVAL, "value": "city", "replaces": "go"}],
        )
        assert (await brain.profile_for("a")) == HOME
    finally:
        await brain.shutdown()


async def test_searches_dreams_and_past_events_cannot_move_the_clock(tmp_path: Path) -> None:
    clock = FixedClock(NOW)
    brain = BrainEngine(AsyncSQLiteStateStore(tmp_path / "scope.db"), clock=clock, profile=HOME)
    await brain.start()
    try:
        await brain.ingest_message(scope_id="a", event_id="arrive", user_input="Arrival")
        move = dict(event_id="arrive", source="observed", facts=[ARRIVAL], agent_timezone="Africa/Casablanca")
        for change in (
            {"source": "dream"}, {"source": "reported"}, {"source": "hypothesis"}, {"episode_id": "past"},
            {"facts": [{**ARRIVAL, "subject": "peer"}]}, {"agent_timezone": "Bad/Zone"},
            {"agent_timezone": "../localtime"}, {"agent_timezone": "UTC+1"},
        ):
            with pytest.raises(ValueError):
                await brain.observe_scene("a", **{**move, **change})
        assert not (await brain.scene_memory("a"))["facts"]
        await brain.observe_scene("a", **move)
        for source, episode in (("dream", None), ("observed", "past"), ("reported", None)):
            await brain.ingest_message(scope_id="a", event_id=source, user_input="Other")
            await brain.observe_scene(
                "a", event_id=source, source=source, episode_id=episode, facts=[{**ARRIVAL, "value": "other"}],
            )
        with pytest.raises(ExpectationConflict):
            await brain.observe_scene("a", **move)
        state = (await brain.ingest_message(scope_id="a", event_id="next", user_input="Hi"))["fast_state"]
        assert state["timezone"] == "Africa/Casablanca"
        assert state["local_now"] == NOW.astimezone(ZoneInfo("Africa/Casablanca")).isoformat()
        for config in (replace(HOME, scene_clock=False), replace(HOME, clock="game")):
            brain.apply_profile(config)
            assert (await brain.profile_for("a")) == config
        brain.apply_profile(HOME)
        assert (await brain.profile_for("a")).timezone == "Africa/Casablanca"
        await brain.clear_expectations("a")
        assert (await brain.profile_for("a")) == HOME
    finally:
        await brain.shutdown()
