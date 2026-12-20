"""Recovery uses elapsed time and the accepted, bounded conflict impulse only."""

from datetime import UTC, datetime

import pytest

from kristina_brain import FixedClock
from kristina_brain.homeostasis import (
    NeurotransmitterPool,
    PersistentHomeostasisManager,
    ScopeHomeostasisState,
)

NOON = datetime(2026, 12, 20, 12, tzinfo=UTC)
START = NOON.timestamp()
SCOPE = "u:day"


async def _conflict(manager: PersistentHomeostasisManager, key: str) -> ScopeHomeostasisState:
    await manager.record_ingest_step(
        scope_id=SCOPE,
        stim_map={"sensor_conflict": 0.9},
        chem_dict={},
        used_llm=False,
        causal_id=key,
        daytime_recovery=True,
    )
    return await manager.load_state(SCOPE)


def _advance(st: ScopeHomeostasisState, seconds: int, *, quiet: bool = False) -> NeurotransmitterPool:
    nt = st.nt_override
    assert nt is not None
    PersistentHomeostasisManager.recover_at(st, nt, now=START + seconds, is_quiet=quiet)
    return nt


@pytest.mark.asyncio
async def test_saturated_channels_decay_towards_real_baseline_and_preserve_external_changes() -> None:
    manager = PersistentHomeostasisManager(clock=FixedClock(NOON, "UTC"))
    initial = NeurotransmitterPool(da=0.12, ne=0.8, gaba=0.94, sht=0.1, ox=0.123456)
    await manager.save_state(SCOPE, ScopeHomeostasisState(nt_override=initial))
    st = await _conflict(manager, "first")
    assert st.pressure == pytest.approx(0.2)
    nt = _advance(st, 7200)
    assert nt.to_mapping(full_precision=True) == pytest.approx(
        {"DA": 0.06, "NE": 0.9, "GABA": 0.97, "5HT": 0.05, "OX": 0.123456}
    )
    assert (await manager.load_state(SCOPE)).pressure == pytest.approx(0.2)
    nt.ne = 0.71
    nt.ox = 0.89
    await manager.save_state(SCOPE, st)
    st = await manager.load_state(SCOPE)
    assert st.pressure == pytest.approx(0.06)
    nt = _advance(st, 14400)
    assert (nt.ne, nt.ox, nt.da) == pytest.approx((0.71, 0.89, 0.09))


@pytest.mark.asyncio
async def test_duplicate_does_not_add_pressure_and_new_impulse_does_not_age_retroactively() -> None:
    clock = FixedClock(NOON, "UTC")
    manager = PersistentHomeostasisManager(clock=clock)
    await _conflict(manager, "first")
    duplicate = await _conflict(manager, "first")
    assert duplicate.last_gate_code == "NOCICEPTIVE_DEDUP_BLOCKED"
    assert duplicate.pressure == pytest.approx(0.36)
    clock.advance(hours=2)
    second = await _conflict(manager, "second")
    assert second.pressure == pytest.approx(0.18 + 0.36)
    clock.advance(hours=2)
    await manager.record_heartbeat(scope_id=SCOPE, chem_dict={}, is_quiet=False)
    assert (await manager.load_state(SCOPE)).pressure == pytest.approx(0.27)


@pytest.mark.asyncio
async def test_expired_pause_is_prorated_and_clock_rollback_never_credits_twice() -> None:
    manager = PersistentHomeostasisManager(clock=FixedClock(NOON, "UTC"))
    st = await _conflict(manager, "first")
    st.respite_until = START + 1800
    st.respite_version = 2
    st.energy.v_cognitive = 0.3
    await manager.save_state(SCOPE, st)
    st = await manager.load_state(SCOPE)
    assert st.respite_version == 2
    _advance(st, 9000)
    assert st.pressure == pytest.approx(0.09)
    assert st.energy.v_cognitive == pytest.approx(0.45)
    _advance(st, 900)
    _advance(st, 9000)
    assert st.pressure == pytest.approx(0.09)
    assert st.energy.v_cognitive == pytest.approx(0.45)


@pytest.mark.asyncio
async def test_frequent_persisted_heartbeats_match_one_long_interval() -> None:
    clock = FixedClock(NOON, "UTC")
    manager = PersistentHomeostasisManager(clock=clock)
    st = await _conflict(manager, "first")
    st.respite_until = START + 1800
    st.energy.v_cognitive = 0.3
    await manager.save_state(SCOPE, st)
    once = _advance(st, 1800)
    for _ in range(1800):
        clock.advance(seconds=1)
        await manager.record_heartbeat(scope_id=SCOPE, chem_dict={}, is_quiet=False)
    frequent = await manager.load_state(SCOPE)
    assert frequent.pressure == pytest.approx(0.18)
    assert frequent.energy.v_cognitive == pytest.approx(0.33)
    assert frequent.nt_override is not None
    assert frequent.nt_override.to_mapping(full_precision=True) == pytest.approx(once.to_mapping(full_precision=True))


@pytest.mark.asyncio
async def test_legacy_override_and_default_ingest_do_not_infer_pressure() -> None:
    manager = PersistentHomeostasisManager(clock=FixedClock(NOON, "UTC"))
    legacy = ScopeHomeostasisState.from_dict({"nt_override": {"NE": 0.72}, "recovered_at": START})
    assert _advance(legacy, 7200).ne == 0.72
    assert legacy.pressure == 0
    await manager.record_ingest_step(
        scope_id=SCOPE, stim_map={"conflict": 0.9}, chem_dict={}, used_llm=False
    )
    st = await manager.load_state(SCOPE)
    _advance(st, 0)
    assert _advance(st, 7200).ne == pytest.approx(0.56)
    assert st.pressure == 0


@pytest.mark.asyncio
async def test_quiet_hours_and_rem_retain_their_own_chemistry() -> None:
    manager = PersistentHomeostasisManager(clock=FixedClock(NOON, "UTC"))
    st = await _conflict(manager, "first")
    st.respite_until = START + 1800
    st.energy.v_cognitive = 0.4
    night = _advance(st, 3600, quiet=True)
    assert (night.ne, night.da, st.energy.v_cognitive) == pytest.approx((0.56 * 0.8, 0.185, 0.52))
    await manager.save_state(SCOPE, st)
    # Without REM, the next day decays toward the rested NE baseline of 0.16.
    morning = _advance(st, 10800)
    assert morning.ne == pytest.approx(0.16 + 0.36 * 0.8 / 2)
    report, _ = await manager.run_sleep_epoch(SCOPE)
    assert report.rem_completed
    after = await manager.load_state(SCOPE)
    assert after.pressure == 0
    assert after.nt_override is not None
    rem_values = after.nt_override.to_mapping(full_precision=True)
    assert _advance(after, 10800).to_mapping(full_precision=True) == rem_values
