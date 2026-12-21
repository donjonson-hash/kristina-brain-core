"""Recording the exact gate must not issue another tick or alter any decision."""
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.profile import DEFAULT_PROFILE


@pytest.mark.parametrize(("hour", "cooldown", "path"), [(12, False, "effective"), (12, True, "clean"), (2, False, "prior_gate")])
async def test_trace_does_not_change_a_tick_or_its_persistence(tmp_path, hour, cooldown, path):
    async def run(flag):
        now = datetime(2026, 1, 1, hour, tzinfo=UTC)
        profile = replace(DEFAULT_PROFILE, timezone="UTC", night_hours=(23, 7), enable_slow_modes_in_decisions=True)
        store = AsyncSQLiteStateStore(tmp_path / f"{flag}.db")
        brain = BrainEngine(store, profile=profile, clock=FixedClock(now))
        await brain.start()
        try:
            if cooldown:
                assert (await brain.claim_proactive_slot("private"))["claimed"]
            await store.save_fast_state_atomic("private", {"state": {"anxiety": 1, "energy": 0.1, "irritation": 0.9},
                                                           "updated_at": now.isoformat()})
            tick = await brain.heartbeat_tick("private", **({"trace_silence": True} if flag else {}))
            return tick, await store.load_fast_state("private"), await store.get_proactive_schedule("private")
        finally:
            await brain.shutdown()

    normal, state, schedule = await run(False)
    traced, state2, schedule2 = await run(True)
    trace = traced.pop("silence_trace")
    assert trace["path"] == path
    assert traced == normal and state == state2 and schedule == schedule2
    assert trace["state"] == state["state"] and "private" not in str(trace)
    if path == "prior_gate":
        assert trace["desires"] is None and trace["gate"]["cause"] == "unknown"
    else:
        assert normal["silence_reason"] == "wants_space"
        assert trace["gate"]["cause"] == "both" and trace["gate"]["conflict"] is False
