"""Brain departments wired into decisions (v1.9.0): motor gates and mood for the product."""

from __future__ import annotations

import dataclasses
import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import Appraisal
from kristina_brain.autonomy import DecisionEngine, DesireEngine
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.pacing import ResponsePacingEngine
from kristina_brain.profile import PersonaProfile

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def _profile(**overrides: Any) -> PersonaProfile:
    base: dict[str, Any] = {"timezone": "UTC", "proactive_threshold": 0.05}
    base.update(overrides)
    return dataclasses.replace(KRISTINA_FIXTURE, **base)


async def _engine(tmp_path: Path, **profile: Any) -> tuple[BrainEngine, FixedClock]:
    clock = FixedClock(NOON, "UTC")
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "wire.db"), profile=_profile(**profile), clock=clock)
    await eng.start()
    return eng, clock


async def _say(eng: BrainEngine, scope: str, reaction: str, intensity: float) -> dict[str, Any]:
    return await eng.ingest_message(
        scope_id=scope,
        event_id=f"ev-{uuid.uuid4().hex[:8]}",
        user_input="сообщение",
        explicit_appraisal=Appraisal(
            reaction=reaction,
            intensity=intensity,
            source_quote="сообщение",
            interest_action="keep",
            topic="t",
            reflection="",
        ),
    )


def _fired(ingest: dict[str, Any]) -> set[str]:
    pulse = ingest.get("neural_pulse") or {}
    return set(pulse.get("opened_motor_gates") or [])


# -- pure decision rules ----------------------------------------------------------------


def test_urgent_gate_holds_outreach_before_desires() -> None:
    strong = {"talk": 0.95, "share": 0.2, "ask": 0.2, "be_alone": 0.0}
    engine = DecisionEngine(threshold=0.5)
    assert engine.decide(strong, {}, now=NOON).action == "message"
    held = engine.decide(strong, {"urgent_gate_active": True}, now=NOON)
    assert held.action == "none" and held.reason == "urgent_escalation_hold"


def test_creative_gate_boosts_only_share() -> None:
    state = {"energy": 0.6, "curiosity": 0.6, "loneliness": 0.4, "creativity": 0.5, "happiness": 0.6}
    base = DesireEngine().calculate(state, {})
    boosted = DesireEngine().calculate(state, {"creative_gate_share_boost": 0.12})
    assert boosted["share"] == pytest.approx(min(1.0, base["share"] + 0.12))
    for k in ("talk", "ask", "be_alone"):
        assert boosted[k] == base[k]


def test_pacing_reports_mood_label() -> None:
    pacing = ResponsePacingEngine()
    assert pacing.calculate({"state": {"energy": 0.3}, "is_night": False}).mood == "tired"
    assert pacing.calculate({"state": {"energy": 0.9}, "is_night": True}).mood == "tired"
    assert pacing.calculate({"state": {"energy": 0.8, "curiosity": 0.8}, "is_night": False}).mood == "curious"
    assert pacing.calculate({"state": {"energy": 0.6, "curiosity": 0.5}, "is_night": False}).mood == "calm"


def test_profile_validates_gate_settings() -> None:
    for bad in (
        {"urgent_gate_hold_hours": -1.0},
        {"urgent_gate_hold_hours": 100.0},
        {"creative_gate_window_hours": 0.0},
        {"creative_gate_share_boost": 0.6},
    ):
        with pytest.raises(ValueError):
            _profile(**bad)
    loaded = PersonaProfile.from_dict({"persona_id": "p", "neural_gates_in_decisions": True, "urgent_gate_hold_hours": 3})
    assert loaded.neural_gates_in_decisions is True and loaded.urgent_gate_hold_hours == 3.0


# -- engine: flag off changes nothing ---------------------------------------------------


@pytest.mark.asyncio
async def test_flag_off_urgent_gate_does_not_touch_the_decision(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        assert "gate_urgent_escalation" in _fired(await _say(eng, "u:1", "frustration", 0.95))
        hb = await eng.heartbeat_tick("u:1")
        assert hb["effective_decision"]["reason"] != "urgent_escalation_hold"
        assert hb["neural_gates"] == {"enabled": False}
    finally:
        await eng.shutdown()


# -- engine: flag on --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_urgent_gate_holds_proactivity_for_the_hold_window(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path, neural_gates_in_decisions=True, urgent_gate_hold_hours=6.0)
    try:
        assert "gate_urgent_escalation" in _fired(await _say(eng, "u:1", "frustration", 0.95))
        clock.advance(hours=2)
        held = await eng.heartbeat_tick("u:1", commit_proactive_send=True)
        assert held["effective_decision"]["action"] == "none"
        assert held["effective_decision"]["reason"] == "urgent_escalation_hold"
        assert held["neural_gates"]["urgent_hold"] is True
        clock.advance(hours=5)
        released = await eng.heartbeat_tick("u:1")
        assert released["neural_gates"]["urgent_hold"] is False
        assert released["effective_decision"]["reason"] != "urgent_escalation_hold"
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_hold_does_not_leak_to_other_scopes(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path, neural_gates_in_decisions=True)
    try:
        await _say(eng, "u:crisis", "frustration", 0.95)
        await _say(eng, "u:calm", "warmth", 0.8)
        calm = await eng.heartbeat_tick("u:calm")
        assert calm["neural_gates"]["urgent_hold"] is False
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_creative_gate_raises_share_within_its_window(tmp_path: Path) -> None:
    eng, clock = await _engine(
        tmp_path, neural_gates_in_decisions=True, creative_gate_window_hours=12.0, creative_gate_share_boost=0.12
    )
    try:
        assert "gate_creative_imagination" in _fired(await _say(eng, "u:1", "curiosity", 0.95))
        hb = await eng.heartbeat_tick("u:1")
        assert hb["neural_gates"]["creative_active"] is True
        assert hb["neural_gates"]["share_boost"] == 0.12
        clock.advance(hours=13)
        later = await eng.heartbeat_tick("u:1")
        assert later["neural_gates"]["creative_active"] is False
        assert later["neural_gates"]["share_boost"] == 0.0
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_ingest_and_heartbeat_expose_mood(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        res = await _say(eng, "u:1", "curiosity", 0.9)
        assert res["response_pacing"]["mood"] in ("calm", "curious", "tired")
        hb = await eng.heartbeat_tick("u:1")
        assert hb["mood"] in ("calm", "curious", "tired")
    finally:
        await eng.shutdown()


def test_profile_api_round_trips_gate_settings(tmp_path: Path) -> None:
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        os.environ.pop(key, None)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "cp.db"), api_key="k")
    h = {"X-API-Key": "k"}
    with TestClient(app) as client:
        r = client.put("/v1/profile", headers=h, json={"neural_gates_in_decisions": True, "urgent_gate_hold_hours": 4})
        assert r.status_code == 200, r.text
        r = client.put("/v1/profile", headers=h, json={"proactive_threshold": 0.5})
        body = r.json()
        assert body["neural_gates_in_decisions"] is True and body["urgent_gate_hold_hours"] == 4.0
        assert client.put("/v1/profile", headers=h, json={"creative_gate_share_boost": 0.9}).status_code == 422


def test_hold_window_is_measured_from_the_last_fire() -> None:
    # Guard for the helper contract: a gate that never fired is never active.
    from kristina_brain.engine import _gate_active

    now = NOON
    assert _gate_active(None, now, timedelta(hours=6)) is False
    assert _gate_active(now - timedelta(hours=5, minutes=59), now, timedelta(hours=6)) is True
    assert _gate_active(now - timedelta(hours=6), now, timedelta(hours=6)) is False
    assert _gate_active(now - timedelta(hours=1), now, timedelta(0)) is False


# -- homeostasis in the decision --------------------------------------------------------


def test_homeostatic_hold_blocks_outreach() -> None:
    strong = {"talk": 0.95, "share": 0.2, "ask": 0.2, "be_alone": 0.0}
    for reason in ("homeostatic_torpor", "homeostatic_biorobot", "gaba_brake"):
        dec = DecisionEngine(threshold=0.5).decide(strong, {"homeostatic_hold_reason": reason}, now=NOON)
        assert dec.action == "none" and dec.reason == reason


async def _set_homeostasis(eng: BrainEngine, scope: str, *, v_cognitive: float | None = None, gaba: float | None = None) -> None:
    from kristina_brain.homeostasis import NeurotransmitterPool

    st = await eng.homeostasis.load_state(scope)
    if v_cognitive is not None:
        st.energy.v_cognitive = v_cognitive
    if gaba is not None:
        st.nt_override = NeurotransmitterPool(da=0.5, ne=0.2, sht=0.6, ox=0.5, gaba=gaba)
    await eng.homeostasis.save_state(scope, st)


@pytest.mark.asyncio
async def test_flag_off_homeostasis_does_not_touch_the_decision(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await _set_homeostasis(eng, "u:1", v_cognitive=0.02, gaba=0.9)
        hb = await eng.heartbeat_tick("u:1")
        assert hb["effective_decision"]["reason"] not in ("homeostatic_torpor", "homeostatic_biorobot", "gaba_brake")
        assert hb["homeostatic_drive"] == {"enabled": False}
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_exhausted_agent_does_not_initiate(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path, homeostasis_in_decisions=True)
    try:
        await _set_homeostasis(eng, "u:1", v_cognitive=0.02)
        hb = await eng.heartbeat_tick("u:1", commit_proactive_send=True)
        assert hb["effective_decision"]["action"] == "none"
        assert hb["effective_decision"]["reason"] == "homeostatic_torpor"
        assert hb["homeostatic_drive"]["regime"] == "torpor"
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_gaba_brake_holds_outreach(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path, homeostasis_in_decisions=True, gaba_outreach_brake=0.55)
    try:
        await _set_homeostasis(eng, "u:1", gaba=0.7)
        hb = await eng.heartbeat_tick("u:1")
        assert hb["effective_decision"]["reason"] == "gaba_brake"
        assert hb["homeostatic_drive"]["gaba"] == pytest.approx(0.7)
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_rested_agent_decides_as_before(tmp_path: Path) -> None:
    for sub in ("on", "off"):
        (tmp_path / sub).mkdir()
    eng_on, _ = await _engine(tmp_path / "on", homeostasis_in_decisions=True)
    eng_off, _ = await _engine(tmp_path / "off")
    try:
        on = await eng_on.heartbeat_tick("u:1")
        off = await eng_off.heartbeat_tick("u:1")
        assert on["homeostatic_drive"]["hold_reason"] is None
        assert on["effective_decision"] == off["effective_decision"]
    finally:
        await eng_on.shutdown()
        await eng_off.shutdown()


@pytest.mark.asyncio
async def test_heartbeat_does_not_persist_homeostasis_side_effects(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path, homeostasis_in_decisions=True)
    try:
        await _set_homeostasis(eng, "u:1", v_cognitive=0.02)
        before = await eng.homeostasis.load_state("u:1")
        await eng.heartbeat_tick("u:1")
        after = await eng.homeostasis.load_state("u:1")
        assert after.energy.torpor_locked == before.energy.torpor_locked
    finally:
        await eng.shutdown()


def test_profile_validates_gaba_brake() -> None:
    for bad in (0.1, 1.5):
        with pytest.raises(ValueError):
            _profile(gaba_outreach_brake=bad)
    assert PersonaProfile.from_dict({"persona_id": "p", "homeostasis_in_decisions": True}).homeostasis_in_decisions
