"""ADR-0003, PR E: the core has no built-in persona; products bring their own character."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from persona_fixtures import KRISTINA_FIXTURE

import kristina_brain
from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import CognitiveAppraiser
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.profile import DEFAULT_PROFILE, PersonaProfile


def _texts(p: PersonaProfile) -> str:
    return " ".join(str(v) for v in dataclasses.asdict(p).values())


def test_default_profile_is_neutral() -> None:
    assert DEFAULT_PROFILE.persona_id == "default" and DEFAULT_PROFILE.timezone == "UTC"
    assert set(DEFAULT_PROFILE.traits.to_dict().values()) == {0.5}
    for word in ("Кристин", "Kristina", "Стокгольм", "Stockholm"):
        assert word not in _texts(DEFAULT_PROFILE)


def test_kristina_is_not_part_of_the_public_api() -> None:
    assert not hasattr(kristina_brain, "DEFAULT_KRISTINA_PROFILE")
    assert "DEFAULT_KRISTINA_PROFILE" not in kristina_brain.__all__
    assert "DEFAULT_PROFILE" in kristina_brain.__all__


@pytest.mark.asyncio
async def test_engine_without_a_profile_is_neutral(tmp_path: Path) -> None:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "n.db"))
    await eng.start()
    try:
        assert eng.profile is DEFAULT_PROFILE
        assert await eng.profile_for("any") is DEFAULT_PROFILE
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_an_explicit_profile_still_wins(tmp_path: Path) -> None:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "k.db"), profile=KRISTINA_FIXTURE)
    await eng.start()
    try:
        assert eng.profile is KRISTINA_FIXTURE
    finally:
        await eng.shutdown()


def test_cloud_without_a_profile_file_is_neutral(tmp_path: Path) -> None:
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY", "BRAIN_CORE_PROFILE_JSON"):
        os.environ.pop(key, None)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "c.db"), api_key="k")
    with TestClient(app) as c:
        prof = c.get("/v1/profile", headers={"X-API-Key": "k"}).json()
    assert prof["persona_id"] == "default" and prof["timezone"] == "UTC"


def test_appraisal_prompt_does_not_leak_wall_time_to_game_characters() -> None:
    from datetime import UTC, datetime

    clock = FixedClock(datetime(2026, 12, 1, 12, 0, tzinfo=UTC), "UTC")
    appraiser = CognitiveAppraiser(None, profile=DEFAULT_PROFILE, clock=clock)  # type: ignore[arg-type]
    wall = appraiser.build_context_header(profile=DEFAULT_PROFILE)
    game = appraiser.build_context_header(profile=dataclasses.replace(DEFAULT_PROFILE, clock="game"))
    assert "2026-12-01T12:00" in wall
    assert "2026-12-01" not in game and "игров" in game


def test_game_npc_pack_promises_no_episodic_memory() -> None:
    from kristina_brain.packs import GAME_NPC_PACK

    prompt = GAME_NPC_PACK.persona_system_prompt.lower()
    for claim in ("persistent memory", "memory of player", "betrayal"):
        assert claim not in prompt
