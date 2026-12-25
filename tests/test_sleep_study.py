"""Separate a night heartbeat from consolidation without changing live sleep policy."""
from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment13 import prepare
from kristina_brain.autonomous.experiment14 import _fork
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.clock import FixedClock


async def test_night_telemetry_is_atomic_survives_restart_and_does_not_repeat(tmp_path, monkeypatch):
    path = tmp_path / "night.db"
    clock = FixedClock(datetime(2026, 12, 25, 22, 59, tzinfo=UTC))
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        await loop.step()
        clock.advance(minutes=1)

        async def fail(*args, **kwargs):
            raise OSError("checkpoint failed")

        with monkeypatch.context() as m:
            m.setattr(loop.db, "save_runtime", fail)
            with pytest.raises(OSError):
                await loop.step()
        assert "last_consolidation" not in await loop.view()
        sample = await loop.step()
        assert sample["night"] and sample["sleep"]
        trace = sample["consolidation"]
        assert trace["epoch"] == sample["sleep_epoch"] == 1
        assert trace["after"] == sample["rails"]["v_cognitive"]
        assert set(trace) == {"before", "after", "epoch", "outcomes"}
        await loop.finish()

    async with AutonomousCore(path, clock=clock) as core:
        clock.advance(minutes=1)
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        after = await loop.step()
        assert after["night"] and not after["sleep"] and "consolidation" not in after
        state = await loop.view()
        assert state["sleeps"] == 1
        assert state["last_consolidation"] == dict(trace, at=sample["at"])


@pytest.mark.parametrize(("case", "first"), [("pause", 13), ("rest", 12)])
async def test_control_only_changes_cognitive_recharge_at_the_first_consolidation(tmp_path, case, first):
    path = tmp_path / "history.db"
    at, forecast = await prepare(path, datetime(2026, 12, 26, 9, tzinfo=UTC), case)
    before = path.read_bytes()
    awake, held, normal = [await _fork(path, at, case, "contact", mode)
                           for mode in ("awake", "hold_reserve", "normal")]
    assert path.read_bytes() == before
    assert not awake["cycles"]
    assert awake["ticks"] == held["ticks"] == normal["ticks"] == 6
    assert held["cycles"][0]["encounter"] == normal["cycles"][0]["encounter"] == first
    assert held["cycles"][0]["before"] == held["cycles"][0]["after"] == normal["cycles"][0]["before"]
    assert normal["cycles"][0]["after"] > normal["cycles"][0]["before"]
    index = first - 11
    assert awake["steps"][:index] == held["steps"][:index] == normal["steps"][:index]
    assert normal["steps"][0]["discovery"]["feature"] == next(iter(forecast["periods"].values()))["discovery"]["feature"]
    a, b, c = (branch["steps"][index] for branch in (awake, held, normal))
    assert a["at"] == b["at"] == c["at"]
    assert a["baseline"] == b["baseline"] == c["baseline"]
    assert a["relief"] == b["relief"] == c["relief"]
    assert a["cost"] == b["cost"] > c["cost"]
    assert a["actual"] == b["actual"] < c["actual"]
    if case == "rest":
        assert b["discovery"]["status"] == "testing"
        assert held["steps"][4]["discovery"]["status"] == "active"
        assert normal["steps"][4]["discovery"]["status"] == "rejected"
