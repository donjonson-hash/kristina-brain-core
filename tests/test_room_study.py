"""A room is observed only after a decision and a successful resource check."""
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment24 import baseline, environment, experiment
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.room import VirtualRoom
from kristina_brain.clock import FixedClock


async def test_equal_information_equal_plans_until_an_observation():
    traces = {case["case"]: case["trace"] for case in await experiment()}
    for trace in traces.values():
        assert trace[0]["next_place"] == "drawer" and not trace[0]["visits"]
        paid = [t for t in trace if t["debited"]]
        assert len(paid) == len(trace[-1]["visits"])
        assert sum(t["debited"] for t in paid) == pytest.approx(trace[-1]["spent"])
        for tick in paid:
            visit = tick["visits"][-1]
            assert visit["planned_at"] < visit["at"]
            assert visit["before"] - visit["after"] == pytest.approx(tick["debited"])
            assert visit["after"] == pytest.approx(tick["reserve"])
    assert traces["remembered"][1]["status"] == "found"
    assert len(traces["remembered"][-1]["visits"]) == 1
    empty, moved = traces["empty"], traces["moved"]
    assert empty[:3] == moved[:3]
    assert empty[1]["visits"][0]["seen"] == []
    assert empty[2]["next_place"] == "shelf"
    assert empty[-1]["status"] == "exhausted"
    assert moved[3]["status"] == "found" and moved[3]["visits"][-1]["seen"] == ["letter"]
    depleted = traces["depleted"][-1]
    assert depleted["reason"] == "insufficient_reserve" and len(depleted["visits"]) == 1
    ordinary, curious, book = (traces[k][-1] for k in ("unexpected", "curious_map", "curious_book"))
    assert ordinary["novelty_readiness"] < 0.45 <= curious["novelty_readiness"] == book["novelty_readiness"]
    assert ordinary["status"] == book["status"] == traces["familiar"][-1]["status"] == "found"
    assert curious["status"] == "redirected" and curious["focus"] == "map"
    assert [v["place"] for v in curious["visits"]] == ["drawer"]


async def ready(path):
    start = datetime(2026, 1, 1, 14, tzinfo=UTC)
    async with AutonomousCore(path, clock=FixedClock(start)) as core:
        await Scheduler(core).begin(60, "UTC")
    at = await baseline(path, start)
    clock = FixedClock(at + timedelta(minutes=1))
    async with AutonomousCore(path, clock=clock, room=environment("moved")) as core:
        tick = await Scheduler(core).step()
        assert tick["inspection"]["status"] == "planned"
    clock.advance(minutes=1)
    return clock


async def test_failed_tick_cannot_commit_a_visit_or_its_debit(tmp_path):
    path = tmp_path / "trial.db"
    clock = await ready(path)
    async with AutonomousCore(path, clock=clock, room=environment("moved")) as core:
        before = (await core._brain.homeostasis.load_state(core._scope)).energy.v_cognitive
        with patch.object(core._db, "log_tick", side_effect=RuntimeError("journal unavailable")):
            with pytest.raises(RuntimeError, match="journal unavailable"):
                await Scheduler(core).step()
        plan = await core._db.inspection("table23")
        assert plan["status"] == "planned" and not plan["visits"]
        assert (await core._brain.homeostasis.load_state(core._scope)).energy.v_cognitive == before
    async with AutonomousCore(path, clock=clock, room=environment("moved")) as core:
        tick = (await Scheduler(core).step())["inspection"]
        assert tick["spent"] == tick["debited"] > 0 and len(tick["visits"]) == 1
        clock.advance(minutes=1)
        next_tick = (await Scheduler(core).step())["inspection"]
        assert next_tick["next_place"] == "shelf" and not next_tick["debited"]


@pytest.mark.parametrize("change", ["source", "room", "scene"])
async def test_invalidated_plan_does_not_open_the_drawer(tmp_path, change):
    path = tmp_path / "trial.db"
    clock = await ready(path)
    room = environment("moved")
    if change == "room":
        room = room.model_copy(update={"room_id": "different"})
    async with AutonomousCore(path, clock=clock, room=room) as core:
        if change == "source":
            async with core._db.turn():
                await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id='mock.early24-letter'"))
        if change == "scene":
            await core.process(dict(type="lab_observation", id="back", text="Предмет.", objects=["letter"]))
        with patch.object(VirtualRoom, "inspect", side_effect=AssertionError("opened prematurely")):
            tick = (await Scheduler(core).step())["inspection"]
        assert tick["status"] == "cancelled" and not tick["debited"] and not tick["visits"]


def test_one_object_cannot_be_observed_in_two_locations():
    with pytest.raises(ValueError, match="only one place"):
        VirtualRoom(room_id="lab", table=(), drawer=("letter",), shelf=("letter",))
