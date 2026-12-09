"""ADR-0005: silence_reason in heartbeat and a slot for client-initiated messages."""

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
from kristina_brain.profile import DEFAULT_PROFILE

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
NIGHT = datetime(2026, 12, 1, 2, 0, tzinfo=UTC)


async def _engine(db: Path, at: datetime, **profile: object) -> tuple[BrainEngine, FixedClock]:
    clock = FixedClock(at, "UTC")
    eng = BrainEngine(AsyncSQLiteStateStore(db), profile=dataclasses.replace(DEFAULT_PROFILE, **profile),
                      clock=clock)
    await eng.start()
    return eng, clock


async def _talk(eng: BrainEngine, scope: str, event: str = "e1") -> None:
    await eng.ingest_message(scope_id=scope, event_id=event, user_input="Привет", explicit_appraisal=Appraisal(
        reaction="warmth", intensity=0.5, source_quote="", interest_action="keep", topic="", reflection=""))


@pytest.mark.asyncio
async def test_silence_reason_names_night_and_a_requested_pause(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path / "a.db", NIGHT, night_hours=(23, 7))
    try:
        await _talk(eng, "u:1")
        assert (await eng.heartbeat_tick("u:1"))["silence_reason"] == "quiet_hours"
    finally:
        await eng.shutdown()

    eng, _ = await _engine(tmp_path / "b.db", NOON, night_hours=(23, 7))
    try:
        await _talk(eng, "u:2")
        await eng.record_assistant_reply(scope_id="u:2", reply_id="r1", reply_text="Отдохни", pause_hours=5)
        assert (await eng.heartbeat_tick("u:2"))["silence_reason"] == "user_requested_space"
        await _talk(eng, "u:3")
        assert (await eng.heartbeat_tick("u:3"))["silence_reason"] in ("", "wants_space")
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_claim_slot_respects_waiting_cooldown_and_daily_limit(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path / "c.db", NOON, proactive_cooldown_seconds=3600)
    try:
        await _talk(eng, "u:1")
        assert (await eng.claim_proactive_slot("u:1"))["reason"] == "cooldown"  # they just talked
        clock.advance(hours=2)
        assert (await eng.claim_proactive_slot("u:1"))["claimed"] is True
        assert (await eng.claim_proactive_slot("u:1"))["reason"] == "cooldown"

        await eng.record_assistant_reply(scope_id="u:1", reply_id="p1", reply_text="Как прошёл экзамен?",
                                         is_proactive=True)
        clock.advance(hours=2)  # cooldown over, but she is waiting for an answer
        blocked = await eng.claim_proactive_slot("u:1")
        assert blocked == {"scope_id": "u:1", "claimed": False, "reason": "awaiting_user_turn"}
    finally:
        await eng.shutdown()

    eng, _ = await _engine(tmp_path / "d.db", NOON, proactive_cooldown_seconds=0)
    try:
        await _talk(eng, "u:9")
        results = [(await eng.claim_proactive_slot("u:9"))["reason"] for _ in range(4)]
        assert results == ["claimed", "claimed", "claimed", "daily_limit"]
    finally:
        await eng.shutdown()


def test_claim_and_silence_over_http(tmp_path: Path) -> None:
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        os.environ.pop(key, None)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "api.db"), api_key="k")
    with TestClient(app) as c:
        t = {"X-API-Key": c.post("/v1/admin/tenants", headers={"X-API-Key": "k"},
                                 json={"tenant_id": "acme"}).json()["api_key"]}
        assert c.post("/v1/ingest", headers=t, json={"scope_id": "u:1", "event_id": "e1", "user_input": "hi"}).status_code == 200
        assert "silence_reason" in c.post("/v1/heartbeat/u:1", headers=t, json={}).json()
        first = c.post("/v1/proactive/claim/u:1", headers=t, json={"intention": "event"})
        assert first.status_code == 200
        assert first.json() == {"scope_id": "u:1", "claimed": False, "reason": "cooldown"}  # they just talked
        assert c.post("/v1/proactive/claim/u:1", headers=t, json={"intention": ""}).status_code == 422
