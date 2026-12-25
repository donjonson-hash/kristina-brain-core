"""A quiet return is a bounded decision and survives restarts without duplicate spending."""
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment23 import absence
from kristina_brain.autonomous.experiment24 import environment
from kristina_brain.autonomous.experiment25 import encounter
from kristina_brain.autonomous.experiment26 import experiment, prepare
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.room import VirtualRoom
from kristina_brain.clock import FixedClock


async def test_return_without_reminders_recovery_and_final_release():
    rows = await experiment()
    traces = {r["case"]: r["trace"] for r in rows}
    for row in rows:
        trace = row["trace"]
        assert row["new_events"] == 0
        paid = [t for t in trace if t["debited"]]
        assert sum(t["debited"] for t in paid) == pytest.approx(trace[-1]["spent"])
        assert len(paid) == len(trace[-1]["visits"]) <= 2
        for t in paid:
            v = t["visits"][-1]
            assert v["planned_at"] < v["at"] and v["after"] == pytest.approx(t["reserve"])
            assert v["before"] - v["after"] == pytest.approx(t["debited"])
    shelf, drawer, empty = (traces[k] for k in ("shelf", "drawer", "empty"))
    assert shelf[0] == drawer[0] == empty[0] and not shelf[0]["visits"]
    assert shelf[:3] == empty[:3] and shelf[2]["next_place"] == "shelf"
    assert drawer[1]["status"] == shelf[3]["status"] == "found"
    assert empty[3]["reason"] == "exhausted"
    assert all(not t["changed"] for t in empty[4:])
    assert traces["recovering"][0]["reason"] == "insufficient_reserve"
    assert traces["recovering"][-1]["status"] == "found"
    assert traces["low_reserve"][-1]["reason"] == traces["expired"][-1]["reason"] == "expired"
    assert traces["other_room"][0]["status"] == "cancelled"
    for key in ("delayed", "faded"):
        last = traces[key][-1]
        assert last["status"] == "released" and last["gain"] < last["cost"]
    assert traces["delayed"][-1]["spent"] > traces["faded"][-1]["spent"] == 0


async def plan(path):
    start = datetime(2026, 1, 1, 14, tzinfo=UTC)
    async with AutonomousCore(path, clock=FixedClock(start)) as core:
        await Scheduler(core).begin(60, "UTC")
    at, _ = await prepare(path, start)
    clock = FixedClock(at + timedelta(hours=1))
    async with AutonomousCore(path, clock=clock, room=environment("moved")) as core:
        assert (await Scheduler(core).step())["retry"]["next_place"] == "drawer"
    clock.advance(minutes=1)
    return clock


async def test_atomic_retry_and_learning_from_the_second_pass(tmp_path):
    path = tmp_path / "atomic.db"
    clock = await plan(path)
    room = environment("moved")
    async with AutonomousCore(path, clock=clock, room=room) as core:
        first = await core._db.inspection("table23")
        before = (await core._brain.homeostasis.load_state(core._scope)).energy.v_cognitive
        with patch.object(core._db, "log_tick", side_effect=RuntimeError("write failed")):
            with pytest.raises(RuntimeError, match="write failed"):
                await Scheduler(core).step()
        assert await core._db.inspection("table23") == first
        assert (await core._brain.homeostasis.load_state(core._scope)).energy.v_cognitive == before
    async with AutonomousCore(path, clock=clock, room=room) as core:
        for status in ("miss", "planned", "found"):
            tick = await Scheduler(core).step()
            assert tick["retry"]["status"] == status
            clock.advance(minutes=1)
        final = await core._db.inspection("table23")
        assert first["visits"] == final["visits"] and first["spent"] == final["spent"] == final["retry"]["spent"]
    later = await encounter(path, clock.now_utc(), 2, room)
    probe = later["trace"][-1]["inspection"]
    assert probe["spatial"]["preferred"] == "shelf"
    assert [v["found"] for v in probe["spatial"]["history"]] == [False, False, False, True]
    assert [v["place"] for v in probe["visits"]] == ["shelf"]


@pytest.mark.parametrize("change", ["source", "returned", "superseded"])
async def test_stale_intention_cannot_inspect_or_debit(tmp_path, change):
    path = tmp_path / "guard.db"
    clock = await plan(path)
    async with AutonomousCore(path, clock=clock, room=environment("moved")) as core:
        if change == "source":
            async with core._db.turn():
                await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id='mock.early24-letter'"))
        elif change == "returned":
            await core.process(absence("returned26", True))
        else:
            await core.process(dict(id="again", type="lab_observation", text="Стол.", objects=["letter", "book"], place="table"))
            signal = absence("gone26")
            signal["availability"]["event_id"] = "again"
            await core.process(signal)
        with patch.object(VirtualRoom, "inspect", side_effect=AssertionError("opened on a stale plan")):
            assert not (await Scheduler(core).step())["retry"]["debited"]
        previous = (await core._db.inspection("table23"))["retry"]
        assert previous["status"] == "cancelled" and not previous["visits"] and not previous["spent"]
