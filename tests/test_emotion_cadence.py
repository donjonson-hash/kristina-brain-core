"""Emotion dynamics must not depend on how often a client calls heartbeat."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.profile import DEFAULT_KRISTINA_PROFILE

DAY = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
NIGHT = datetime(2026, 12, 1, 23, 30, tzinfo=UTC)


async def _run(tmp_path: Path, start: datetime, step_min: int, hours: float) -> dict[str, float]:
    clock = FixedClock(start, "UTC")
    eng = BrainEngine(
        AsyncSQLiteStateStore(tmp_path / f"c{step_min}.db"),
        profile=dataclasses.replace(DEFAULT_KRISTINA_PROFILE, timezone="UTC"),
        clock=clock,
    )
    await eng.start()
    try:
        await eng.heartbeat_tick("u:1")
        for _ in range(int(hours * 60 / step_min)):
            clock.advance(minutes=step_min)
            await eng.heartbeat_tick("u:1")
        state: dict[str, float] = (await eng.emotions.get_emotional_state("u:1"))["state"]
        return state
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("start", [DAY, NIGHT], ids=["day", "night"])
async def test_drift_is_independent_of_heartbeat_cadence(tmp_path: Path, start: datetime) -> None:
    hourly = await _run(tmp_path, start, 60, 3)
    for step in (15, 1):
        frequent = await _run(tmp_path, start, step, 3)
        for axis in ("energy", "loneliness", "creativity"):
            assert frequent[axis] == pytest.approx(hourly[axis], abs=0.04), (step, axis, frequent, hourly)


@pytest.mark.asyncio
async def test_night_does_not_drain_energy_to_zero_with_minute_ticks(tmp_path: Path) -> None:
    state = await _run(tmp_path, NIGHT, 1, 3)
    assert state["energy"] > 0.3
    assert state["creativity"] < 0.95
