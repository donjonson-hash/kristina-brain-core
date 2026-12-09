"""ADR-0003, PR D: a character can live by the game's clock (night falls in the game)."""

from __future__ import annotations

import dataclasses
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import Appraisal
from kristina_brain.characters import compose_profile, profile_to_dict
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.profile import PersonaProfile

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)  # wall clock: midday in UTC
ENGINE = dataclasses.replace(KRISTINA_FIXTURE, timezone="UTC")
GUARD = {"clock": "game", "night_hours": [22, 6]}


async def _engine(tmp_path: Path) -> tuple[BrainEngine, FixedClock]:
    clock = FixedClock(NOON, "UTC")
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "gt.db"), profile=ENGINE, clock=clock)
    await eng.start()
    return eng, clock


def _neutral() -> Appraisal:
    return Appraisal(reaction="neutral", intensity=0.0, source_quote="", interest_action="keep", topic="", reflection="")


async def _ingest(eng: BrainEngine, scope: str, event: str, **kw: Any) -> dict[str, Any]:
    return await eng.ingest_message(scope_id=scope, event_id=event, user_input="hi", explicit_appraisal=_neutral(), **kw)


async def _state(eng: BrainEngine, scope: str) -> dict[str, Any]:
    return await eng.emotions.get_emotional_state(scope, profile=await eng.profile_for(scope))


# -- profile -------------------------------------------------------------------------------


def test_clock_defaults_to_wall_and_round_trips() -> None:
    assert ENGINE.clock == "wall" and ENGINE.game_day_minutes == 0.0
    game = compose_profile(ENGINE, {"clock": "game", "game_day_minutes": 48}, character_id="npc")
    assert game.clock == "game" and game.game_day_minutes == 48.0
    assert PersonaProfile.from_dict(profile_to_dict(game)) == game


@pytest.mark.parametrize("sheet", [{"clock": "moon"}, {"game_day_minutes": -1}, {"game_day_minutes": 100000}])
def test_invalid_clock_settings_are_rejected(sheet: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        compose_profile(ENGINE, sheet, character_id="npc")


# -- engine --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_night_follows_the_game_hour_not_the_wall_clock(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await eng.set_character("guard", GUARD)
        await _ingest(eng, "npc:tor", "e1", character_id="guard", game_hour=23)
        night = await _state(eng, "npc:tor")
        assert night["is_night"] is True  # wall clock says noon
        assert night["clock"] == "game" and night["local_hour"] == pytest.approx(23.0)

        await eng.heartbeat_tick("npc:tor")  # no hour: the last reported one holds
        assert (await _state(eng, "npc:tor"))["is_night"] is True

        await eng.heartbeat_tick("npc:tor", game_hour=9.5)
        assert (await _state(eng, "npc:tor"))["is_night"] is False
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_game_hour_advances_with_the_game_day_length(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        # 24 real minutes per game day: one game hour per real minute
        await eng.set_character("guard", {**GUARD, "game_day_minutes": 24})
        await _ingest(eng, "npc:tor", "e1", character_id="guard", game_hour=21)
        assert (await _state(eng, "npc:tor"))["is_night"] is False
        clock.advance(minutes=2)
        state = await _state(eng, "npc:tor")
        assert state["local_hour"] == pytest.approx(23.0) and state["is_night"] is True
        clock.advance(minutes=9)  # 23 + 9 -> 8 next game morning
        state = await _state(eng, "npc:tor")
        assert state["local_hour"] == pytest.approx(8.0) and state["is_night"] is False
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_game_clock_without_a_reported_hour_is_daytime(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await eng.set_character("owl", {"clock": "game", "night_hours": [0, 23]})
        await eng.bind_scope("npc:owl", "owl")
        state = await _state(eng, "npc:owl")
        assert state["is_night"] is False and state["local_hour"] is None
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_wall_clock_characters_ignore_game_hour(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await _ingest(eng, "npc:plain", "e1", game_hour=23)
        state = await _state(eng, "npc:plain")
        assert state["is_night"] is False and state["clock"] == "wall" and state["local_hour"] == 12
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_game_clock_survives_emotional_updates(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        await eng.set_character("guard", GUARD)
        await _ingest(eng, "npc:tor", "e1", character_id="guard", game_hour=23)
        clock.advance(minutes=30)
        await _ingest(eng, "npc:tor", "e2")  # evolves the state without an hour
        assert (await _state(eng, "npc:tor"))["is_night"] is True
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_two_worlds_keep_their_own_time(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await eng.set_character("guard", GUARD)
        await _ingest(eng, "npc:north", "e1", character_id="guard", game_hour=23)
        await _ingest(eng, "npc:south", "e2", character_id="guard", game_hour=11)
        assert (await _state(eng, "npc:north"))["is_night"] is True
        assert (await _state(eng, "npc:south"))["is_night"] is False
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("hour", [-1, 24, 99.5, float("nan")])
async def test_invalid_game_hour_is_rejected(tmp_path: Path, hour: float) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await eng.set_character("guard", GUARD)
        with pytest.raises(ValueError):
            await _ingest(eng, "npc:tor", "e1", character_id="guard", game_hour=hour)
        with pytest.raises(ValueError):
            await eng.heartbeat_tick("npc:tor", game_hour=hour)
    finally:
        await eng.shutdown()


# -- HTTP ----------------------------------------------------------------------------------


def test_game_hour_over_http(tmp_path: Path) -> None:
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        os.environ.pop(key, None)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "api.db"), api_key="k")
    h = {"X-API-Key": "k"}
    with TestClient(app) as c:
        tenant = c.post("/v1/admin/tenants", headers=h, json={"tenant_id": "acme"}).json()
        t = {"X-API-Key": tenant["api_key"]}
        assert c.put("/v1/characters/guard", headers=t, json=GUARD).status_code == 200
        r = c.post("/v1/ingest", headers=t, json={
            "scope_id": "npc:tor", "event_id": "e1", "user_input": "hi", "character_id": "guard", "game_hour": 23})
        assert r.status_code == 200, r.text
        assert c.get("/v1/state/npc:tor", headers=t).json()["fast_state"]["is_night"] is True
        hb = c.post("/v1/heartbeat/npc:tor", headers=t, json={"game_hour": 10})
        assert hb.status_code == 200, hb.text
        assert c.get("/v1/state/npc:tor", headers=t).json()["fast_state"]["is_night"] is False
        bad = c.post("/v1/heartbeat/npc:tor", headers=t, json={"game_hour": 30})
        assert bad.status_code == 422


@pytest.mark.asyncio
async def test_for_llm_shows_the_game_hour_for_game_characters(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await eng.set_character("guard", GUARD)
        await _ingest(eng, "npc:tor", "e0", character_id="guard")
        assert (await _state(eng, "npc:tor"))["for_llm"].startswith("Game time: not reported yet")

        await _ingest(eng, "npc:tor", "e1", character_id="guard", game_hour=23.5)
        line = (await _state(eng, "npc:tor"))["for_llm"]
        assert line.startswith("Game time: 23:30 (night). Mood: energy=")
        assert "12:00" not in line  # the wall clock says noon

        await _ingest(eng, "user:1", "e2")  # wall-clock scopes keep the localized line
        assert (await _state(eng, "user:1"))["for_llm"].startswith("Локальное время")
    finally:
        await eng.shutdown()


def test_ingest_reaction_moves_the_mood_and_unknown_ones_are_rejected(tmp_path: Path) -> None:
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        os.environ.pop(key, None)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "api.db"), api_key="k")
    h = {"X-API-Key": "k"}
    with TestClient(app) as c:
        tenant = c.post("/v1/admin/tenants", headers=h, json={"tenant_id": "acme"}).json()
        t = {"X-API-Key": tenant["api_key"]}

        def ingest(scope: str, event: str, **extra: Any) -> Any:
            return c.post("/v1/ingest", headers=t, json={
                "scope_id": scope, "event_id": event, "user_input": "The player slapped the guard.", **extra})

        def irritation(scope: str) -> float:
            return c.get(f"/v1/state/{scope}", headers=t).json()["fast_state"]["state"]["irritation"]

        assert ingest("npc:a", "e1").status_code == 200
        neutral = irritation("npc:a")
        assert ingest("npc:b", "e1", reaction="frustration", intensity=0.9).status_code == 200
        assert irritation("npc:b") > neutral + 0.1

        for bad in ({"reaction": "anger"}, {"reaction": ""}, {"reaction": "warmth", "intensity": 1.5},
                    {"reaction": "warmth", "intensity": -0.1}):
            r = ingest("npc:c", "e-bad", **bad)
            assert r.status_code == 422, (bad, r.text)
        assert c.get("/v1/state/npc:c", headers=t).json()["fast_state"]["recent_experiences"] == []
