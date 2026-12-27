"""Contact observations, independent sleep and explicitly directed plasticity."""

from __future__ import annotations

import asyncio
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
from kristina_brain.autonomy import DesireEngine
from kristina_brain.control_plane import create_control_plane_app
from kristina_brain.learning import (
    AFFINITY_GAIN,
    OUTREACH_PATH_SYNAPSES,
    LearningState,
    outreach_multiplier,
)
from kristina_brain.neuro import DEFAULT_SYNAPSE_WEIGHTS
from kristina_brain.postgres_store import create_state_store
from kristina_brain.profile import PersonaProfile
from kristina_brain.state_store import StateStore

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
NIGHT = datetime(2026, 12, 2, 2, 0, tzinfo=UTC)


def _profile(**overrides: Any) -> PersonaProfile:
    base: dict[str, Any] = {"timezone": "UTC", "proactive_threshold": 0.05, "adaptive_learning": True}
    base.update(overrides)
    return dataclasses.replace(KRISTINA_FIXTURE, **base)


async def _engine(
    tmp_path: Path, *, at: datetime = NOON, store: StateStore | None = None, **profile: Any
) -> tuple[BrainEngine, FixedClock]:
    clock = FixedClock(at, "UTC")
    eng = BrainEngine(store or AsyncSQLiteStateStore(tmp_path / "learn.db"), profile=_profile(**profile), clock=clock)
    await eng.start()
    return eng, clock


async def _send_proactive(eng: BrainEngine, scope: str) -> None:
    hb = await eng.heartbeat_tick(scope, commit_proactive_send=True)
    assert hb["effective_decision"]["action"] == "message", hb["effective_decision"]
    await eng.confirm_proactive_delivery(scope, reservation_id=hb["reservation_id"], delivery_id=uuid.uuid4().hex)


async def _reply(eng: BrainEngine, scope: str, reaction: str, intensity: float = 0.8) -> dict[str, Any]:
    return await eng.ingest_message(
        scope_id=scope,
        event_id=f"ev-{uuid.uuid4().hex[:8]}",
        user_input="ответ пользователя",
        explicit_appraisal=Appraisal(
            reaction=reaction,
            intensity=intensity,
            source_quote="ответ",
            interest_action="keep",
            topic="t",
            reflection="Observation for the contact test",
        ),
    )


# -- pure functions ---------------------------------------------------------------------


def test_outreach_multiplier_is_neutral_until_trained_and_bounded() -> None:
    assert outreach_multiplier(DEFAULT_SYNAPSE_WEIGHTS, DEFAULT_SYNAPSE_WEIGHTS, 0.15) == 1.0
    up = {k: DEFAULT_SYNAPSE_WEIGHTS[k] * 1.02 for k in OUTREACH_PATH_SYNAPSES}
    assert outreach_multiplier(up, DEFAULT_SYNAPSE_WEIGHTS, 0.15) == pytest.approx(1.05)
    huge = {k: 1.0 for k in OUTREACH_PATH_SYNAPSES}
    assert outreach_multiplier(huge, DEFAULT_SYNAPSE_WEIGHTS, 0.15) == 1.15
    down = {k: 0.0 for k in OUTREACH_PATH_SYNAPSES}
    assert outreach_multiplier(down, DEFAULT_SYNAPSE_WEIGHTS, 0.15) == 0.85


def test_contact_gap_and_old_scores_cannot_manufacture_an_urge_to_write() -> None:
    state = {"energy": 0.6, "curiosity": 0.6, "loneliness": 0.4, "creativity": 0.5, "happiness": 0.6}
    base = DesireEngine().calculate(state)
    assert DesireEngine().calculate(state, {"hours_since_contact": 72, "learned_outreach_multiplier": 1.15}) == base


def test_profile_validates_learning_settings() -> None:
    for bad in (
        {"learning_reply_window_hours": 0.1},
        {"learning_auto_sleep_interval_hours": 0.5},
        {"learning_max_outreach_shift": 0.9},
    ):
        with pytest.raises(ValueError):
            _profile(**bad)
    loaded = PersonaProfile.from_dict({"persona_id": "p", "adaptive_learning": True, "learning_max_outreach_shift": 0.2})
    assert loaded.adaptive_learning is True and loaded.learning_max_outreach_shift == 0.2


# -- flag off: nothing changes ----------------------------------------------------------


@pytest.mark.asyncio
async def test_disabled_by_default_changes_nothing(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path, adaptive_learning=False)
    try:
        await _send_proactive(eng, "u:off")
        res = await _reply(eng, "u:off", "warmth")
        assert res["learning_outcome"] is None
        hb = await eng.heartbeat_tick("u:off")
        assert hb["learning"] == {"enabled": False}
        assert await eng.store.get_learning_state("u:off") is None
    finally:
        await eng.shutdown()


# -- contact observations ---------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("reaction", ["warmth", "frustration", "concern", "neutral", "curiosity"])
@pytest.mark.parametrize("minutes", [1, 719])
async def test_reply_is_observed_once_without_scoring(tmp_path: Path, reaction: str, minutes: int) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        scope = "u:response"
        await _send_proactive(eng, scope)
        clock.advance(minutes=minutes)
        first = await _reply(eng, scope, reaction, 0.9)
        assert first["learning_outcome"] == {"outcome": "replied", "reward": 0.0, "pending_rewards": 0}
        assert first["fast_state"]["recent_experiences"][-1]["reaction"] == reaction
        clock.advance(minutes=1)
        assert (await _reply(eng, scope, reaction))["learning_outcome"] is None
        status = await eng.get_learning_status(scope)
        assert status["pending_outcomes"] == 0 and len(status["recent_outcomes"]) == 1
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_timeout_is_observed_once_without_guessing_why(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path, learning_reply_window_hours=6.0)
    try:
        await _send_proactive(eng, "u:silent")
        clock.advance(hours=3)
        assert (await eng.heartbeat_tick("u:silent"))["learning"]["outcome"] is None  # window still open
        clock.advance(hours=4)
        hb = await eng.heartbeat_tick("u:silent")
        assert hb["learning"]["outcome"] == {"outcome": "no_reply_in_window", "reward": 0.0, "pending_rewards": 0}
        assert (await eng.heartbeat_tick("u:silent"))["learning"]["outcome"] is None
        late = await _reply(eng, "u:silent", "warmth")
        assert late["learning_outcome"] is None  # the observation window has closed
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_time_alone_does_not_raise_loneliness(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        await _send_proactive(eng, "u:pause")
        before = (await eng.emotions.get_emotional_state("u:pause"))["state"]
        clock.advance(hours=9)
        await eng.heartbeat_tick("u:pause")
        after = (await eng.emotions.get_emotional_state("u:pause"))["state"]
        assert after["loneliness"] == before["loneliness"]
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("reaction", [None, "warmth", "frustration"])
async def test_auto_sleep_remains_available_without_social_reward(tmp_path: Path, reaction: str | None) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        scope = "u:learner"
        await _send_proactive(eng, scope)
        clock.advance(minutes=20)
        if reaction:
            await _reply(eng, scope, reaction, 1.0)
        # Let a creative experience affect sleep even in the no-input arm.
        await eng.apply_experience(scope_id=scope, reaction="curiosity", mode_deltas={"creativity_357": 0.45})
        clock.set_utc(NIGHT)
        hb = await eng.heartbeat_tick(scope)
        sleep = hb["learning"]["auto_sleep"]
        assert sleep["ran"] and sleep["outcomes_used"] == 0 and sleep["reward_signal"] == 0.0
        assert sleep["synapses_adjusted"] == 0 and not sleep["synapse_deltas"]
        assert sleep["report"]["dream_seed"] and sleep["modes_drifted"] > 0
        # The full report rides along, so a client can tell the night's dream without a second sleep.
        assert sleep["report"]["scope_id"] == scope and "dream_seed" in sleep["report"]
        assert sleep["report"]["synapse_deltas"] == sleep["synapse_deltas"]

        clock.advance(hours=1)
        assert (await eng.heartbeat_tick(scope))["learning"]["auto_sleep"] is None  # interval not elapsed

        clock.set_utc(datetime(2026, 12, 2, 12, 0, tzinfo=UTC))
        day = await eng.heartbeat_tick(scope)
        assert "auto_sleep" not in day["learning"]  # never sleeps outside quiet hours
        assert day["learning"]["outreach_multiplier"] == 1.0
        status = await eng.get_learning_status(scope)
        assert status["pending_outcomes"] == 0 and status["last_auto_sleep_at"] == NIGHT.isoformat()
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [-0.4, 0.9])
async def test_legacy_contact_scores_never_reach_new_sleep(tmp_path: Path, score: float) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        scope = "u:migrated"
        old = {"reward_sum": score, "reward_count": 1, "recent_outcomes": [{"reward": score}]}
        assert await eng.store.commit_learning_state(scope, old, expected_rev=0)
        await eng.pulse_synapses(scope, {"sensor_warmth": 1.0, "sensor_silence_window": 1.0})
        clock.set_utc(NIGHT)
        result = (await eng.heartbeat_tick(scope))["learning"]["auto_sleep"]
        assert result["reward_signal"] == 0 and not result["synapse_deltas"]
        stored = await eng.store.get_learning_state(scope)
        assert stored and stored["reward_count"] == stored["reward_sum"] == 0
        assert stored["recent_outcomes"] == old["recent_outcomes"]
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_failed_consolidation_releases_sleep_slot_and_preserves_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        scope = "u:fail"
        await _send_proactive(eng, scope)
        clock.advance(minutes=5)
        await _reply(eng, scope, "warmth")

        async def boom(*_a: Any, **_k: Any) -> dict[str, Any]:
            raise RuntimeError("disk full")

        monkeypatch.setattr(eng, "run_sleep_consolidation", boom)
        clock.set_utc(NIGHT)
        assert (await eng.heartbeat_tick(scope))["learning"]["auto_sleep"] == {
            "ran": False,
            "error": "consolidation_failed",
        }
        status = await eng.get_learning_status(scope)
        assert status["pending_outcomes"] == 0 and status["last_auto_sleep_at"] is None
        assert status["recent_outcomes"][0]["outcome"] == "replied"
    finally:
        await eng.shutdown()


async def _assert_single_auto_sleep(store: StateStore, tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path, at=NIGHT, store=store)
    try:
        scope = f"u:race-{uuid.uuid4().hex[:6]}"
        results = await asyncio.gather(*[eng.heartbeat_tick(scope) for _ in range(6)])
        ran = [r["learning"]["auto_sleep"] for r in results if r["learning"]["auto_sleep"]]
        assert len(ran) == 1 and ran[0]["ran"] is True
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_concurrent_night_heartbeats_sleep_once_sqlite(tmp_path: Path) -> None:
    await _assert_single_auto_sleep(AsyncSQLiteStateStore(tmp_path / "race.db"), tmp_path)


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL not set — PG runs in CI")
@pytest.mark.asyncio
async def test_concurrent_night_heartbeats_sleep_once_postgres(tmp_path: Path) -> None:
    await _assert_single_auto_sleep(create_state_store(os.environ["TEST_DATABASE_URL"]), tmp_path)


@pytest.mark.asyncio
async def test_learning_state_cas(tmp_path: Path) -> None:
    store = AsyncSQLiteStateStore(tmp_path / "cas.db")
    await store.initialize()
    try:
        assert await store.get_learning_state("s") is None
        assert await store.commit_learning_state("s", LearningState().to_dict(), expected_rev=0) is True
        assert await store.commit_learning_state("s", LearningState().to_dict(), expected_rev=0) is False
        st = await store.get_learning_state("s")
        assert st is not None and st["rev"] == 1
    finally:
        await store.close()


# -- control plane ------------------------------------------------------------------------


def test_profile_api_keeps_learning_settings_on_unrelated_patch(tmp_path: Path) -> None:
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        os.environ.pop(key, None)
    app = create_control_plane_app(store=AsyncSQLiteStateStore(tmp_path / "cp.db"), api_key="k")
    h = {"X-API-Key": "k"}
    with TestClient(app) as client:
        r = client.put("/v1/profile", headers=h, json={"adaptive_learning": True, "learning_max_outreach_shift": 0.2})
        assert r.status_code == 200 and r.json()["adaptive_learning"] is True
        r = client.put("/v1/profile", headers=h, json={"proactive_threshold": 0.5})
        assert r.json()["adaptive_learning"] is True and r.json()["learning_max_outreach_shift"] == 0.2
        assert client.put("/v1/profile", headers=h, json={"learning_max_outreach_shift": 0.9}).status_code == 422
        status = client.get("/v1/learning/u:api", headers=h)
        assert status.status_code == 200 and status.json()["outreach_multiplier"] == 1.0
        assert client.get("/v1/learning/u:api").status_code == 401


def test_learning_status_through_the_multitenant_gateway(tmp_path: Path) -> None:
    """Tenant keys reach /v1/learning, scoped to their own namespace (as on brain.drydock.co)."""
    for key in ("BRAIN_CONTROL_NO_AUTH", "BRAIN_CONTROL_API_KEY"):
        os.environ.pop(key, None)
    db = tmp_path / "gw.db"

    async def seed() -> None:
        store = AsyncSQLiteStateStore(db)
        await store.initialize()
        try:
            st = LearningState(last_auto_sleep_at=NIGHT.isoformat())
            assert await store.commit_learning_state("t$acme$u:1", st.to_dict(), expected_rev=0)
        finally:
            await store.close()

    asyncio.run(seed())
    app = create_control_plane_app(store=AsyncSQLiteStateStore(db), api_key="master-key")
    op = {"X-API-Key": "master-key"}
    with TestClient(app) as client:
        acme = client.post("/v1/admin/tenants", headers=op, json={"tenant_id": "acme"}).json()["api_key"]
        beta = client.post("/v1/admin/tenants", headers=op, json={"tenant_id": "beta"}).json()["api_key"]

        own = client.get("/v1/learning/u:1", headers={"X-API-Key": acme})
        assert own.status_code == 200, own.text
        assert own.json()["scope_id"] == "u:1"  # internal t$acme$ prefix is stripped
        assert own.json()["last_auto_sleep_at"] == NIGHT.isoformat()

        other = client.get("/v1/learning/u:1", headers={"X-API-Key": beta})
        assert other.status_code == 200 and other.json()["last_auto_sleep_at"] is None

        spoof = client.get("/v1/learning/t$acme$u:1", headers={"X-API-Key": beta})
        assert spoof.status_code == 403
        assert client.get("/v1/learning/t$acme$u:1").status_code == 403


# -- long runs and explicit training ---------------------------------------------------------------------------


async def _days(eng: BrainEngine, clock: FixedClock, scope: str, first: int, count: int, *, warm: bool) -> list[float]:
    """One confirmed message a day, with or without a reply, then a night of sleep."""
    seen: list[float] = []
    for day in range(first, first + count):
        clock.set_utc(NOON + timedelta(days=day))
        await _send_proactive(eng, scope)
        if warm:
            clock.advance(minutes=20)
            await _reply(eng, scope, "warmth", 1.0)
        clock.set_utc(NIGHT + timedelta(days=day))
        night = await eng.heartbeat_tick(scope)
        assert night["learning"]["auto_sleep"]["ran"] is True
        seen.append((await eng.get_learning_status(scope))["outreach_multiplier"])
    return seen


@pytest.mark.asyncio
async def test_four_weeks_of_replies_then_two_weeks_of_silence(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path, learning_reply_window_hours=3.0)
    try:
        warm = await _days(eng, clock, "u:changed", 0, 28, warm=True)
        silent = await _days(eng, clock, "u:changed", 28, 14, warm=False)
        assert warm + silent == [1.0] * 42
        weights = await eng.synapses.synapse_weights("u:changed")
        for key in OUTREACH_PATH_SYNAPSES:
            assert weights[key] == DEFAULT_SYNAPSE_WEIGHTS[key]
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("shift", [0.1, 0.15, 0.3])
async def test_explicit_training_respects_weight_limits(tmp_path: Path, shift: float) -> None:
    eng, clock = await _engine(tmp_path, learning_max_outreach_shift=shift)
    try:
        for _ in range(12):
            await eng.pulse_synapses("u:band", {"sensor_warmth": 0.95, "sensor_silence_window": 0.95})
            await eng.run_sleep_consolidation("u:band", reward_signal=1.0)
            clock.advance(hours=24)
        weights = await eng.synapses.synapse_weights("u:band")
        assert outreach_multiplier(weights, DEFAULT_SYNAPSE_WEIGHTS, shift) == pytest.approx(1.0 + shift)
        for key in OUTREACH_PATH_SYNAPSES:
            base = DEFAULT_SYNAPSE_WEIGHTS[key]
            assert weights[key] <= base * (1.0 + shift / AFFINITY_GAIN) + 1e-9
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_a_manual_sleep_without_adaptive_learning_keeps_its_rule(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path, adaptive_learning=False)
    key = "inter_rapport_drive->gate_proactive_outreach"
    try:
        for _ in range(12):
            await eng.pulse_synapses("u:manual", {"sensor_warmth": 0.95, "sensor_silence_window": 0.95})
            await eng.run_sleep_consolidation("u:manual", reward_signal=1.0)
            clock.advance(hours=24)
        weights = await eng.synapses.synapse_weights("u:manual")
        assert weights[key] > DEFAULT_SYNAPSE_WEIGHTS[key] * (1.0 + 0.15 / AFFINITY_GAIN)
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_old_weights_are_preserved_but_cannot_steer_preview_or_live_decisions(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        for scope, weight in (("u:high", 0.97), ("u:low", 0.12)):
            await eng.synapses.ensure_circuit(scope)
            for key in OUTREACH_PATH_SYNAPSES:
                source, target = key.split("->")
                await eng.synapses.register_custom_synapse(
                    scope, source_id=source, target_id=target, weight=weight, plasticity=0.12
                )
        outcomes = []
        for scope in ("u:high", "u:low"):
            before = await eng.synapses.synapse_weights(scope)
            preview = (await eng.preview_proactive(scope))["variants"][0]
            tick = await eng.heartbeat_tick(scope)
            assert (await eng.get_learning_status(scope))["outreach_multiplier"] == 1.0
            assert tick["effective_decision"] == preview["effective_decision"]
            assert await eng.synapses.synapse_weights(scope) == before
            outcomes.append(tick["effective_decision"])
        assert outcomes[0] == outcomes[1]
    finally:
        await eng.shutdown()
