"""Closed-loop self-learning (learning.py): outcome rewards, credit assignment,
automatic sleep, and learned synapses steering the proactive decision."""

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
    IGNORED_REWARD,
    OUTREACH_PATH_SYNAPSES,
    LearningState,
    outreach_multiplier,
    reply_reward,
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
            reflection="",
        ),
    )


# -- pure functions ---------------------------------------------------------------------


def test_reply_reward_shape() -> None:
    fast_warm = reply_reward("warmth", 1.0, 0.1, 12.0)
    slow_warm = reply_reward("warmth", 1.0, 11.0, 12.0)
    assert 0.9 < fast_warm <= 1.0
    assert 0.0 < slow_warm < fast_warm
    assert reply_reward("frustration", 1.0, 0.1, 12.0) == -1.0
    assert reply_reward("frustration", 1.0, 0.1, 12.0) == reply_reward("frustration", 1.0, 11.0, 12.0)
    assert reply_reward("neutral", 0.5, 1.0, 12.0) > 0.0
    assert reply_reward("unknown", 1.0, 0.1, 12.0) == 0.0


def test_outreach_multiplier_is_neutral_until_trained_and_bounded() -> None:
    assert outreach_multiplier(DEFAULT_SYNAPSE_WEIGHTS, DEFAULT_SYNAPSE_WEIGHTS, 0.15) == 1.0
    up = {k: DEFAULT_SYNAPSE_WEIGHTS[k] * 1.02 for k in OUTREACH_PATH_SYNAPSES}
    assert outreach_multiplier(up, DEFAULT_SYNAPSE_WEIGHTS, 0.15) == pytest.approx(1.05)
    huge = {k: 1.0 for k in OUTREACH_PATH_SYNAPSES}
    assert outreach_multiplier(huge, DEFAULT_SYNAPSE_WEIGHTS, 0.15) == 1.15
    down = {k: 0.0 for k in OUTREACH_PATH_SYNAPSES}
    assert outreach_multiplier(down, DEFAULT_SYNAPSE_WEIGHTS, 0.15) == 0.85


def test_desire_engine_applies_multiplier_only_to_outreach() -> None:
    state = {"energy": 0.6, "curiosity": 0.6, "loneliness": 0.4, "creativity": 0.5, "happiness": 0.6}
    base = DesireEngine().calculate(state, {})
    boosted = DesireEngine().calculate(state, {"learned_outreach_multiplier": 1.1})
    for k in ("talk", "share", "ask"):
        assert boosted[k] == pytest.approx(min(1.0, base[k] * 1.1))
    assert boosted["be_alone"] == base["be_alone"]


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


# -- outcome rewards --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_warm_reply_is_rewarded_exactly_once(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        await _send_proactive(eng, "u:warm")
        clock.advance(hours=1)
        first = await _reply(eng, "u:warm", "warmth", 0.9)
        assert first["learning_outcome"]["outcome"] == "replied"
        assert first["learning_outcome"]["reward"] > 0.8
        clock.advance(minutes=5)
        second = await _reply(eng, "u:warm", "warmth", 0.9)
        assert second["learning_outcome"] is None  # only the first reply after the message counts
        status = await eng.get_learning_status("u:warm")
        assert status["pending_outcomes"] == 1
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_irritated_reply_is_negative(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        await _send_proactive(eng, "u:angry")
        clock.advance(minutes=10)
        res = await _reply(eng, "u:angry", "frustration", 0.9)
        assert res["learning_outcome"]["reward"] < -0.9
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_no_reply_within_window_counts_as_ignored_once(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path, learning_reply_window_hours=6.0)
    try:
        await _send_proactive(eng, "u:silent")
        clock.advance(hours=3)
        assert (await eng.heartbeat_tick("u:silent"))["learning"]["outcome"] is None  # window still open
        clock.advance(hours=4)
        hb = await eng.heartbeat_tick("u:silent")
        assert hb["learning"]["outcome"] == {"outcome": "ignored", "reward": IGNORED_REWARD, "pending_rewards": 1}
        assert (await eng.heartbeat_tick("u:silent"))["learning"]["outcome"] is None
        late = await _reply(eng, "u:silent", "warmth")
        assert late["learning_outcome"] is None  # already judged as ignored
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_proactive_send_marks_outreach_pathway_eligible(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await _send_proactive(eng, "u:credit")
        _, synapses, _ = await eng.synapses._load_circuit("u:credit")
        traces = {k: synapses[k].eligibility_trace for k in OUTREACH_PATH_SYNAPSES}
        assert traces["sensor_silence_window->inter_rapport_drive"] > 0.5
        assert traces["inter_rapport_drive->gate_proactive_outreach"] > 0.5
    finally:
        await eng.shutdown()


# -- automatic sleep and its effect on the decision ----------------------------------------


@pytest.mark.asyncio
async def test_auto_sleep_learns_from_rewards_and_raises_outreach(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        scope = "u:learner"
        await _send_proactive(eng, scope)
        clock.advance(minutes=20)
        await _reply(eng, scope, "warmth", 1.0)

        clock.set_utc(NIGHT)
        hb = await eng.heartbeat_tick(scope)
        sleep = hb["learning"]["auto_sleep"]
        assert sleep["ran"] is True and sleep["outcomes_used"] == 1 and sleep["reward_signal"] > 0.8
        assert sleep["synapses_adjusted"] >= 2
        assert all(sleep["synapse_deltas"][k] > 0 for k in OUTREACH_PATH_SYNAPSES if k in sleep["synapse_deltas"])
        # The full report rides along, so a client can tell the night's dream without a second sleep.
        assert sleep["report"]["scope_id"] == scope and "dream_seed" in sleep["report"]
        assert sleep["report"]["synapse_deltas"] == sleep["synapse_deltas"]

        clock.advance(hours=1)
        assert (await eng.heartbeat_tick(scope))["learning"]["auto_sleep"] is None  # interval not elapsed

        clock.set_utc(datetime(2026, 12, 2, 12, 0, tzinfo=UTC))
        day = await eng.heartbeat_tick(scope)
        assert "auto_sleep" not in day["learning"]  # never sleeps outside quiet hours
        assert day["learning"]["outreach_multiplier"] > 1.0
        status = await eng.get_learning_status(scope)
        assert status["pending_outcomes"] == 0 and status["last_auto_sleep_at"] == NIGHT.isoformat()
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_ignored_messages_teach_restraint(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path, learning_reply_window_hours=2.0, proactive_cooldown_seconds=0)
    try:
        scope = "u:ignorer"
        await _send_proactive(eng, scope)
        clock.advance(hours=3)
        await eng.heartbeat_tick(scope)  # judged as ignored
        clock.set_utc(NIGHT)
        sleep = (await eng.heartbeat_tick(scope))["learning"]["auto_sleep"]
        assert sleep["reward_signal"] == IGNORED_REWARD
        clock.set_utc(datetime(2026, 12, 2, 12, 0, tzinfo=UTC))
        assert (await eng.heartbeat_tick(scope))["learning"]["outreach_multiplier"] < 1.0
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_failed_consolidation_restores_rewards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
        assert status["pending_outcomes"] == 1 and status["last_auto_sleep_at"] is None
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
            st = LearningState(reward_sum=1.5, reward_count=3)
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
        assert own.json()["pending_outcomes"] == 3 and own.json()["pending_reward_mean"] == 0.5

        other = client.get("/v1/learning/u:1", headers={"X-API-Key": beta})
        assert other.status_code == 200 and other.json()["pending_outcomes"] == 0

        spoof = client.get("/v1/learning/t$acme$u:1", headers={"X-API-Key": beta})
        assert spoof.status_code == 403
        assert client.get("/v1/learning/t$acme$u:1").status_code == 403


# -- forgetting ---------------------------------------------------------------------------


async def _days(eng: BrainEngine, clock: FixedClock, scope: str, first: int, count: int, *, warm: bool) -> list[float]:
    """One confirmed message a day, answered warmly or ignored, then a night of learning."""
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
async def test_a_person_who_falls_silent_is_noticed_within_two_weeks(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path, learning_reply_window_hours=3.0)
    try:
        warm = await _days(eng, clock, "u:changed", 0, 28, warm=True)
        silent = await _days(eng, clock, "u:changed", 28, 14, warm=False)
        assert warm[-1] == 1.15
        assert silent[-1] <= warm[-1] - 0.05
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("shift", [0.1, 0.15, 0.3])
async def test_weights_stop_where_the_profile_limit_is_reached(tmp_path: Path, shift: float) -> None:
    eng, clock = await _engine(tmp_path, learning_max_outreach_shift=shift)
    try:
        seen = await _days(eng, clock, "u:band", 0, 40, warm=True)
        assert seen[-1] == pytest.approx(1.0 + shift)
        weights = await eng.synapses.synapse_weights("u:band")
        for key in OUTREACH_PATH_SYNAPSES:
            base = DEFAULT_SYNAPSE_WEIGHTS[key]
            assert weights[key] <= base * (1.0 + shift / AFFINITY_GAIN) + 1e-9
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_a_surplus_learned_before_the_limit_existed_is_cut_on_the_next_learning_night(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        await eng.synapses.ensure_circuit("u:old")
        for key in OUTREACH_PATH_SYNAPSES:
            source, target = key.split("->")
            await eng.synapses.register_custom_synapse(
                "u:old", source_id=source, target_id=target, weight=0.97, plasticity=0.12
            )
        assert (await eng.get_learning_status("u:old"))["outreach_multiplier"] == 1.15
        silent = await _days(eng, clock, "u:old", 0, 14, warm=False)
        assert silent[-1] <= 1.10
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
async def test_a_limit_of_zero_mutes_the_shift_without_erasing_what_was_learned(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        assert (await _days(eng, clock, "u:muted", 0, 14, warm=True))[-1] > 1.1
        eng.profile = _profile(learning_max_outreach_shift=0.0)
        eng._forget_characters()
        assert (await _days(eng, clock, "u:muted", 14, 2, warm=True))[-1] == 1.0
        eng.profile = _profile()
        eng._forget_characters()
        assert (await eng.get_learning_status("u:muted"))["outreach_multiplier"] > 1.1
    finally:
        await eng.shutdown()
