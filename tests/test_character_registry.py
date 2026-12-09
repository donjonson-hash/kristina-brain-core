"""ADR-0003, PR B: a character per persona, resolved per scope by the core.

Cascade: character sheet -> character of the bound soul (affect_scope) ->
tenant default (``__default__`` in the scope's tenant namespace) -> engine profile.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import Appraisal
from kristina_brain.characters import DEFAULT_CHARACTER_ID, compose_profile, profile_to_dict, tenant_default_id
from kristina_brain.postgres_store import create_state_store
from kristina_brain.profile import PersonaProfile

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
ENGINE = dataclasses.replace(KRISTINA_FIXTURE, timezone="UTC", proactive_threshold=0.05)

GUARD = {
    "display_name": "Tor the Guard",
    "traits": {"extraversion": 0.1, "neuroticism": 0.9, "openness": 0.2, "agreeableness": 0.2, "conscientiousness": 0.9},
    "proactive_threshold": 1.0,
}
BARD = {
    "display_name": "Lia the Bard",
    "traits": {"extraversion": 0.95, "neuroticism": 0.1, "openness": 0.95, "agreeableness": 0.9, "conscientiousness": 0.3},
    "proactive_threshold": 0.05,
}


async def _engine(tmp_path: Path, store: Any = None) -> BrainEngine:
    eng = BrainEngine(store or AsyncSQLiteStateStore(tmp_path / "chr.db"), profile=ENGINE, clock=FixedClock(NOON, "UTC"))
    await eng.start()
    return eng


def _neutral() -> Appraisal:
    return Appraisal(reaction="neutral", intensity=0.0, source_quote="", interest_action="keep", topic="", reflection="")


async def _state(eng: BrainEngine, scope: str, affect: str | None = None) -> dict[str, Any]:
    profile = await eng.profile_for(scope, affect_scope=affect)
    return await eng.emotions.get_emotional_state(affect or scope, profile=profile)


# -- pure helpers -------------------------------------------------------------------------


def test_profile_round_trips_through_a_dict() -> None:
    assert PersonaProfile.from_dict(profile_to_dict(ENGINE)) == ENGINE


def test_partial_sheet_inherits_and_template_starts_from_a_pack() -> None:
    p = compose_profile(ENGINE, {"proactive_threshold": 0.9, "traits": {"neuroticism": 0.8}}, character_id="guard")
    assert p.proactive_threshold == 0.9
    assert p.traits.neuroticism == 0.8 and p.traits.extraversion == ENGINE.traits.extraversion  # partial traits merge
    assert p.timezone == ENGINE.timezone and p.persona_id == "guard"
    npc = compose_profile(ENGINE, {"template": "game_npc", "proactive_threshold": 0.9}, character_id="smith")
    assert npc.proactive_threshold == 0.9
    assert npc.custom_modes  # the game_npc pack's modes


@pytest.mark.parametrize("sheet", [{"no_such_field": 1}, {"proactive_threshold": 2.0}, {"template": "nope"}, {"traits": {"x": 1}}])
def test_invalid_sheets_are_rejected(sheet: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        compose_profile(ENGINE, sheet, character_id="bad")


def test_tenant_default_follows_the_scope_namespace() -> None:
    assert tenant_default_id("t$acme$npc:tor") == "t$acme$" + DEFAULT_CHARACTER_ID
    assert tenant_default_id("t$beta$npc:tor") == "t$beta$" + DEFAULT_CHARACTER_ID
    assert tenant_default_id("npc:tor") == DEFAULT_CHARACTER_ID


# -- engine ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_without_characters_the_engine_profile_is_used(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        assert await eng.profile_for("npc:anyone") is ENGINE
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_two_npcs_in_one_engine_have_different_characters(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await eng.set_character("guard", GUARD)
        await eng.set_character("bard", BARD)
        tor = await eng.heartbeat_tick("npc:tor", character_id="guard")
        lia = await eng.heartbeat_tick("npc:lia", character_id="bard")
        assert tor["effective_decision"]["action"] == "none"
        assert lia["effective_decision"]["action"] == "message"
        tor_state, lia_state = await _state(eng, "npc:tor"), await _state(eng, "npc:lia")
        assert tor_state["traits"]["neuroticism"] == 0.9 and lia_state["traits"]["neuroticism"] == 0.1
        assert tor_state["state"]["anxiety"] > lia_state["state"]["anxiety"]
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_one_archetype_many_instances_share_temperament_not_memory(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await eng.set_character("guard", GUARD)
        for scope in ("npc:guard-1", "npc:guard-2"):
            await eng.bind_scope(scope, "guard")
        await eng.ingest_message(
            scope_id="npc:guard-1", event_id="e1", user_input="you are a coward",
            explicit_appraisal=Appraisal(reaction="frustration", intensity=0.9, source_quote="coward",
                                         interest_action="keep", topic="", reflection=""),
        )
        one, two = await _state(eng, "npc:guard-1"), await _state(eng, "npc:guard-2")
        assert one["traits"] == two["traits"]
        assert one["state"]["irritation"] > two["state"]["irritation"]
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_cascade_character_over_tenant_default_over_engine(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await eng.set_character("t$acme$" + DEFAULT_CHARACTER_ID, {"traits": {"openness": 0.05}, "timezone": "Asia/Tokyo"})
        await eng.set_character("t$acme$guard", {"proactive_threshold": 0.9})
        await eng.bind_scope("t$acme$npc:tor", "t$acme$guard")
        tor = await eng.profile_for("t$acme$npc:tor")
        assert tor.proactive_threshold == 0.9 and tor.traits.openness == 0.05 and tor.timezone == "Asia/Tokyo"
        unbound = await eng.profile_for("t$acme$npc:villager")
        assert unbound.traits.openness == 0.05 and unbound.proactive_threshold == ENGINE.proactive_threshold
        other_tenant = await eng.profile_for("t$beta$npc:villager")
        assert other_tenant is ENGINE  # acme's default never leaks to beta
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_character_id_binds_the_soul_and_relationships_inherit_it(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await eng.set_character("guard", GUARD)
        await eng.ingest_message(
            scope_id="npc:tor:p:1", event_id="e1", user_input="hi", explicit_appraisal=_neutral(),
            affect_scope="npc:tor", character_id="guard",
        )
        assert await eng.store.get_scope_character("npc:tor") == "guard"
        assert (await eng.profile_for("npc:tor:p:2", affect_scope="npc:tor")).proactive_threshold == 1.0
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_updates_and_deletes_take_effect_immediately(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await eng.set_character("guard", GUARD)
        await eng.bind_scope("npc:tor", "guard")
        assert (await eng.profile_for("npc:tor")).proactive_threshold == 1.0
        await eng.set_character("guard", {**GUARD, "proactive_threshold": 0.3})
        assert (await eng.profile_for("npc:tor")).proactive_threshold == 0.3
        assert await eng.delete_character("guard") is True
        assert await eng.profile_for("npc:tor") is ENGINE
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_invalid_sheet_and_unknown_character_are_refused(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        with pytest.raises(ValueError):
            await eng.set_character("bad", {"proactive_threshold": 5})
        assert await eng.get_character("bad") is None
        with pytest.raises(ValueError):
            await eng.bind_scope("npc:tor", "ghost")
        with pytest.raises(ValueError):
            await eng.heartbeat_tick("npc:tor", character_id="ghost")
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_get_character_shows_sheet_and_effective_profile(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await eng.set_character("guard", GUARD)
        got = await eng.get_character("guard")
        assert got is not None and got["sheet"] == GUARD and got["rev"] == 1
        assert got["effective"]["proactive_threshold"] == 1.0
        assert got["effective"]["timezone"] == ENGINE.timezone  # inherited
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_no_leak_between_characters_under_concurrency(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await eng.set_character("guard", GUARD)
        await eng.set_character("bard", BARD)
        scopes = [(f"npc:g{i}", "guard") for i in range(6)] + [(f"npc:b{i}", "bard") for i in range(6)]

        async def turn(scope: str, character: str) -> None:
            await eng.ingest_message(scope_id=scope, event_id=f"e-{uuid.uuid4().hex[:6]}", user_input="hi",
                                     explicit_appraisal=_neutral(), character_id=character)
            await eng.heartbeat_tick(scope)

        await asyncio.gather(*(turn(s, c) for s, c in scopes))
        for scope, character in scopes:
            state = await _state(eng, scope)
            assert state["traits"]["neuroticism"] == (0.9 if character == "guard" else 0.1), scope
    finally:
        await eng.shutdown()


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL not set — PG runs in CI")
@pytest.mark.asyncio
async def test_characters_on_postgres(tmp_path: Path) -> None:
    eng = await _engine(tmp_path, store=create_state_store(os.environ["TEST_DATABASE_URL"]))
    try:
        cid = f"guard-{uuid.uuid4().hex[:6]}"
        await eng.set_character(cid, GUARD)
        await eng.bind_scope(f"npc:{cid}", cid)
        assert (await eng.profile_for(f"npc:{cid}")).proactive_threshold == 1.0
        assert (await eng.get_character(cid))["rev"] == 1  # type: ignore[index]
        assert await eng.delete_character(cid) is True
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_hot_profile_update_reaches_cached_scopes(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        assert (await eng.profile_for("npc:villager")).proactive_threshold == ENGINE.proactive_threshold
        updated = dataclasses.replace(ENGINE, proactive_threshold=0.77)
        eng.apply_profile(updated)
        assert await eng.profile_for("npc:villager") is updated
    finally:
        await eng.shutdown()
