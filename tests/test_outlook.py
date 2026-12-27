"""Compare real SQLite branches from one evening and exercise interrupted cycles."""
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment15 import experiment
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.clock import FixedClock


async def test_frozen_forecast_can_be_wrong_or_lose_its_subject():
    study, = await experiment()
    assert [x["wake"]["samples"] for x in study["training"]] == [1, 2, 3]
    assert all(x["wake"]["status"] == "collecting" and "predicted" not in x["wake"] for x in study["training"])
    f = study["forecast"]
    assert f["choice"] == dict(evening="decline", predicted="consider", plan=True)
    assert "actual" not in f and "error" not in f and "exp15" not in str(f)
    cases = {b["case"]: b["result"] for b in study["branches"]}
    for branch in study["branches"]:
        result = branch["result"]
        if branch["case"] == "missed":
            assert result["status"] == "skipped" and "actual" not in result
            assert branch["samples_after"] == 3
            continue
        assert branch["samples_after"] == 4
        assert result["status"] == "reviewed"
        assert result["predicted"] == f["predicted"] and result["before"] == f["before"]
        assert f["choice"].items() <= result["choice"].items()
    assert cases["quiet"]["choice"]["actual"] == "consider"
    assert cases["load"]["choice"]["actual"] == "decline"
    for key in f["predicted"]:
        assert cases["quiet"]["error"][key] < cases["quiet"]["baseline_error"][key]
    assert cases["load"]["error"]["v_cognitive"] > cases["load"]["baseline_error"]["v_cognitive"]
    for case in ("closed", "replaced", "unavailable"):
        assert cases[case]["choice"]["cancelled"] and "actual" not in cases[case]["choice"]


async def test_one_pair_per_local_night_even_on_retry_after_rollback(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 16, 30, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "evening.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "Asia/Colombo")
        first = await loop.step()
        assert first["outlook"]["target"] == "2026-12-26T01:30:00+00:00"
        clock.advance(minutes=45)
        assert "outlook" not in await loop.step()
        clock.advance(minutes=15)
        assert (await loop.step())["sleep"]
        clock.advance(hours=8)
        with patch.object(loop.db, "log_tick", side_effect=RuntimeError("interrupted")):
            with pytest.raises(RuntimeError, match="interrupted"):
                await loop.step()
        assert (await loop.db.outlook())["history"] == []
        assert (await loop.step())["outlook"]["samples"] == 1
        assert await loop.step() is None
        clock.advance(minutes=1)
        await loop.step()
        pair, = (await loop.db.outlook())["history"]
        assert pair["first"] == first["seq"] and pair["last"] == 4


@pytest.mark.parametrize("reason", ["zone", "late", "no_evening"])
async def test_incomplete_or_incomparable_nights_never_train(tmp_path, reason):
    clock = FixedClock(datetime(2026, 3, 28, 22, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "timing.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        if reason != "no_evening":
            await loop.step()
        clock.advance(hours=1)
        assert (await loop.step())["sleep"]
        if reason == "zone":
            await loop.begin(60, "Europe/London")
        clock.set_utc(clock.now_utc() + timedelta(hours=9 if reason == "late" else 8))
        await loop.step()
        record = await loop.db.outlook()
        assert not record["history"] and "pending" not in record


async def test_previous_depletion_can_predict_depletion_without_any_object(tmp_path):
    clock = FixedClock(datetime(2026, 1, 1, 22, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "drain.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(3600, "UTC")
        for night in range(3):
            await loop.step()
            clock.advance(hours=1)
            assert (await loop.step())["sleep"]
            clock.advance(minutes=479)
            # Each successive wake-up is busier than the previous one.
            for i in range(4 * (night + 1)):
                await core.process(dict(id=f"load-{night}-{i}", type="lab_observation", text="Фон.",
                                        reaction="neutral", intensity=0.0))
            clock.advance(minutes=1)
            await loop.step()
            clock.advance(hours=15)
        f = (await loop.step())["outlook"]
        assert f["predicted"]["v_cognitive"] < f["before"]["v_cognitive"]
        assert "choice" not in f and "actual" not in f
