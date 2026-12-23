"""A character changed by another process takes effect on the next turn here."""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
import pytest_asyncio
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.characters import DEFAULT_CHARACTER_ID

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
ENGINE = dataclasses.replace(KRISTINA_FIXTURE, timezone="UTC", proactive_threshold=0.05)
Workers = tuple[BrainEngine, BrainEngine]


@pytest_asyncio.fixture
async def workers(tmp_path: Path) -> AsyncIterator[Workers]:
    """Two engines with their own store objects over one database, as two processes have."""
    a, b = (
        BrainEngine(AsyncSQLiteStateStore(tmp_path / "shared.db"), profile=ENGINE, clock=FixedClock(NOON, "UTC"))
        for _ in range(2)
    )
    await a.start()
    await b.start()
    yield a, b
    await a.shutdown()
    await b.shutdown()


async def _threshold(eng: BrainEngine, scope: str = "npc:tor") -> float:
    return (await eng.profile_for(scope)).proactive_threshold


@pytest.mark.asyncio
async def test_edit_and_delete_reach_the_other_worker(workers: Workers) -> None:
    a, b = workers
    await a.set_character("guard", {"proactive_threshold": 0.9})
    await a.bind_scope("npc:tor", "guard")
    assert await _threshold(b) == 0.9
    await a.set_character("guard", {"proactive_threshold": 0.3})
    assert await _threshold(b) == 0.3
    await a.delete_character("guard")
    assert await b.profile_for("npc:tor") is ENGINE


@pytest.mark.asyncio
async def test_recreated_character_is_not_mistaken_for_the_deleted_one(workers: Workers) -> None:
    a, b = workers
    await a.set_character("guard", {"proactive_threshold": 0.9})
    await a.bind_scope("npc:tor", "guard")
    assert await _threshold(b) == 0.9
    await a.delete_character("guard")
    # The revision starts from 1 again, so it cannot tell the two sheets apart.
    assert (await a.set_character("guard", {"proactive_threshold": 0.4}))["rev"] == 1
    assert await _threshold(b) == 0.4


@pytest.mark.asyncio
async def test_new_binding_reaches_the_other_worker(workers: Workers) -> None:
    a, b = workers
    assert await b.profile_for("npc:tor") is ENGINE
    await a.set_character("guard", {"proactive_threshold": 0.9})
    await a.bind_scope("npc:tor", "guard")
    assert await _threshold(b) == 0.9


@pytest.mark.asyncio
async def test_changed_default_reaches_characters_that_inherit_from_it(workers: Workers) -> None:
    a, b = workers
    await a.set_character("t$acme$guard", {"display_name": "Tor"})
    await a.bind_scope("t$acme$npc:tor", "t$acme$guard")
    assert await _threshold(b, "t$acme$npc:tor") == ENGINE.proactive_threshold
    await a.set_character("t$acme$" + DEFAULT_CHARACTER_ID, {"proactive_threshold": 0.7})
    assert await _threshold(b, "t$acme$npc:tor") == 0.7
    assert await b.profile_for("t$beta$npc:tor") is ENGINE


@pytest.mark.asyncio
async def test_unchanged_character_is_not_composed_again(workers: Workers) -> None:
    a, b = workers
    await a.set_character("guard", {"proactive_threshold": 0.9})
    await a.bind_scope("npc:tor", "guard")
    assert await b.profile_for("npc:tor") is await b.profile_for("npc:tor")
