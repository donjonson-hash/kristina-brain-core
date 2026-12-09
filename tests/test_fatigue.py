"""ADR-0006: fatigue shapes replies, not perception; energy recovers with elapsed time."""

from __future__ import annotations

import dataclasses
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import Appraisal
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.homeostasis import DAY_RECOVERY_CAP
from kristina_brain.profile import DEFAULT_PROFILE

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
NIGHT = datetime(2026, 12, 2, 2, 0, tzinfo=UTC)
PROFILE = dataclasses.replace(DEFAULT_PROFILE, night_hours=(23, 7), language="ru")


def _warm() -> Appraisal:
    return Appraisal("warmth", 0.7, "привет", "keep", "t", "приятно")


async def _engine(tmp_path: Path, at: datetime = NOON) -> tuple[BrainEngine, FixedClock]:
    clock = FixedClock(at, "UTC")
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "f.db"), profile=PROFILE, clock=clock)
    await eng.start()
    return eng, clock


async def _set_cognitive(eng: BrainEngine, scope: str, value: float) -> None:
    st = await eng.homeostasis.load_state(scope)
    st.energy.v_cognitive = value
    await eng.homeostasis.save_state(scope, st)


async def _cognitive(eng: BrainEngine, scope: str) -> float:
    return (await eng.homeostasis.load_state(scope)).energy.v_cognitive


@pytest.mark.asyncio
async def test_exhausted_she_still_hears_and_the_reply_costs_energy(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await eng.ingest_message(scope_id="u:1", event_id="e1", user_input="привет", explicit_appraisal=_warm())
        await _set_cognitive(eng, "u:1", 0.03)  # торпор
        before = (await eng.emotions.get_emotional_state("u:1"))["state"]["happiness"]
        res = await eng.ingest_message(scope_id="u:1", event_id="e2", user_input="обнимаю",
                                       explicit_appraisal=_warm())
        assert res["fatigue"]["level"] == "exhausted"
        assert res["fatigue"]["for_llm"].startswith("Энергия: вымотана")
        after = (await eng.emotions.get_emotional_state("u:1"))["state"]["happiness"]
        assert after > before  # тепло дошло, несмотря на торпор
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_every_appraised_reply_spends_energy(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await eng.ingest_message(scope_id="u:1", event_id="e1", user_input="привет", explicit_appraisal=_warm())
        start = await _cognitive(eng, "u:1")
        for i in range(5):
            await eng.ingest_message(scope_id="u:1", event_id=f"m{i}", user_input="ещё", explicit_appraisal=_warm())
        assert await _cognitive(eng, "u:1") < start - 0.1  # усталость копится и от оценок клиента
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_she_recovers_during_the_day_with_elapsed_time_up_to_a_cap(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        await eng.ingest_message(scope_id="u:1", event_id="e1", user_input="привет", explicit_appraisal=_warm())
        await _set_cognitive(eng, "u:1", 0.03)
        clock.advance(hours=4)
        res = await eng.ingest_message(scope_id="u:1", event_id="e2", user_input="как ты?",
                                       explicit_appraisal=_warm())
        v = res["homeostasis"]["rails"]["v_cognitive"]
        assert 0.03 + 0.24 - 0.05 < v <= 0.03 + 0.24  # +0.06/ч за 4 часа, минус цена реплики
        assert res["fatigue"]["level"] != "exhausted"

        clock.advance(hours=12)
        await eng.ingest_message(scope_id="u:1", event_id="e3", user_input="утро", explicit_appraisal=_warm())
        assert await _cognitive(eng, "u:1") <= DAY_RECOVERY_CAP  # днём не выше потолка
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_night_recovery_follows_time_not_the_number_of_ticks(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path, at=NIGHT)
    try:
        await eng.ingest_message(scope_id="u:1", event_id="e1", user_input="привет", explicit_appraisal=_warm())
        await _set_cognitive(eng, "u:1", 0.2)
        await eng.heartbeat_tick("u:1")
        base = await _cognitive(eng, "u:1")
        for _ in range(10):  # десять тиков за минуту почти ничего не дают
            clock.advance(seconds=6)
            await eng.heartbeat_tick("u:1")
        assert await _cognitive(eng, "u:1") - base < 0.01
        clock.advance(hours=2)
        await eng.heartbeat_tick("u:1")
        assert await _cognitive(eng, "u:1") - base > 0.2  # +0.12/ч ночью
    finally:
        await eng.shutdown()


def test_fatigue_is_part_of_the_state_over_http(tmp_path: Path) -> None:
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        os.environ.pop(key, None)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "api.db"), api_key="k")
    with TestClient(app) as c:
        t = {"X-API-Key": c.post("/v1/admin/tenants", headers={"X-API-Key": "k"},
                                 json={"tenant_id": "acme"}).json()["api_key"]}
        r = c.post("/v1/ingest", headers=t, json={"scope_id": "u:1", "event_id": "e1", "user_input": "hi",
                                                  "reaction": "warmth"})
        assert r.json()["fatigue"]["level"] in {"rested", "steady"}
        state = c.get("/v1/state/u:1", headers=t).json()
        assert state["fatigue"]["level"] in {"rested", "steady"} and state["fatigue"]["for_llm"].startswith("Energy")
        assert "regime" in state["homeostasis"]
