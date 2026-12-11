"""Character lines (ADR-0008 step 3): learned-state inheritance + maladaptation reset.

A new character instance inherits the ancestor's behavioral drift through
``inherit_traits`` (child = α·parent + (1−α)·prior) and drops maladapted traits
through ``maladaptation_reset`` (max|t|·pressure > threshold → residual decay).
Only agents/NPC -- state comes from the governor store, never from user text.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path

import pytest
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
BASE = dataclasses.replace(KRISTINA_FIXTURE, timezone="UTC")
GOV = dataclasses.replace(BASE, governor_in_decisions=True, governor_axes=("attachment", "impulsivity"))


async def _engine(tmp_path: Path) -> BrainEngine:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "line.db"), profile=GOV, clock=FixedClock(NOON, "UTC"))
    await eng.start()
    return eng


async def _seed_source(eng: BrainEngine, scope: str = "line:parent", drift: float = 0.6) -> None:
    await eng.apply_drift_event(scope, {"attachment": drift})


async def test_spawn_inherits_blended_traits(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await eng.set_character("guard", {"display_name": "Guard"})
        await _seed_source(eng, drift=0.6)
        out = await eng.inherit_character_line(
            "line:parent",
            "line:child",
            alpha=0.4,
            threshold=1.0,  # θ_r too high to fire: pure inheritance
            prior={"impulsivity": 0.4},
            character_id="guard",
        )
    finally:
        await eng.shutdown()
    # child = α·parent + (1−α)·prior over the union of axes
    assert out["drift"] == {"attachment": 0.24, "impulsivity": 0.24}
    assert out["maladaptation_reset"] is False
    assert out["alpha"] == 0.4
    assert out["source"] == "line:parent" and out["target"] == "line:child"


async def test_spawn_applies_maladaptation_reset(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await _seed_source(eng, drift=0.6)
        out = await eng.inherit_character_line(
            "line:parent", "line:child", alpha=0.4, threshold=0.1, prior={"impulsivity": 0.4}, pressure=1.0
        )
    finally:
        await eng.shutdown()
    assert out["maladaptation_reset"] is True
    assert out["drift"] == {"attachment": 0.03, "impulsivity": 0.03}  # residual 0.125


async def test_spawn_persists_the_child_state(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await _seed_source(eng, drift=0.6)
        await eng.inherit_character_line("line:parent", "line:child", alpha=0.4, threshold=1.0)
        gd = (await eng.heartbeat_tick("line:child"))["governor_decision"]
    finally:
        await eng.shutdown()
    assert gd["drift"] == 0.24  # the child's ladder starts from the inherited drift
    assert gd["intervention"] == "none"  # 0.24 < t_hint


async def test_spawn_validates_shape_and_alpha(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        with pytest.raises(ValueError, match="must differ"):
            await eng.inherit_character_line("line:a", "line:a", alpha=0.4, threshold=1.0)
        with pytest.raises(ValueError, match="no learned state"):
            await eng.inherit_character_line("line:ghost", "line:child", alpha=0.4, threshold=1.0)
        await _seed_source(eng)
        with pytest.raises(ValueError, match="alpha"):
            await eng.inherit_character_line("line:parent", "line:child", alpha=0.9, threshold=1.0)
    finally:
        await eng.shutdown()


async def test_reset_maladapted_traits(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        await _seed_source(eng, drift=0.6)
        out = await eng.reset_maladapted_traits("line:parent", pressure=1.0, threshold=0.1)
        assert out["maladaptation_reset"] is True
        assert out["drift"] == {"attachment": 0.075}  # 0.6 · 0.125
        idle = await eng.reset_maladapted_traits("line:parent", pressure=0.0, threshold=0.1)
        assert idle["maladaptation_reset"] is False
        assert idle["drift"] == {"attachment": 0.075}
        with pytest.raises(ValueError, match="no learned state"):
            await eng.reset_maladapted_traits("line:ghost", pressure=1.0, threshold=0.1)
    finally:
        await eng.shutdown()
