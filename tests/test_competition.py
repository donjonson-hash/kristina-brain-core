"""Competing plans must share one real budget and stay grounded across restarts."""
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment27 import condition, environment, experiment, prepare
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.room import VirtualRoom
from kristina_brain.clock import FixedClock


async def test_paired_histories_tie_revision_and_deferred_choice():
    traces = {row["case"]: row["trace"] for row in await experiment()}
    for trace in traces.values():
        paid = [t for t in trace if t["debited"]]
        for tick in paid:
            assert tick["status"] == "chosen" and tick["observed"]
            assert tick["spent"] == tick["debited"] == pytest.approx(0.035)
            assert tick["selected"] not in tick["deferred"]
        if paid:
            assert paid[0]["reserve"] < 0.35
    assert traces["original"] == traces["reverse"]
    first, other = traces["original"][0], traces["positive"][0]
    assert first["mood"] == other["mood"] and first["reserve"] == other["reserve"]
    assert first["options"][1:] == other["options"][1:]
    assert traces["original"][1]["selected"] == "letter"
    assert traces["positive"][1]["selected"] == "book"
    assert traces["curious"][1]["selected"] == "map"
    three = traces["three"][1]
    assert all(o["gain"] > o["cost"] for o in three["options"])
    assert three["selected"] == "book" and set(three["deferred"]) == {"map", "letter"}
    revised = traces["revised"]
    assert [(t["status"], t["selected"]) for t in revised[:3]] == [
        ("planned", "letter"), ("revised", "map"), ("chosen", "map")]
    assert [t["selected"] for t in revised if t["debited"]] == ["map"]
    resume = [t for t in traces["resume"] if t["debited"]]
    assert [t["selected"] for t in resume] == ["book", "letter"]
    assert resume[1]["minute"] - resume[0]["minute"] >= 60 and resume[1]["deferred"] == ["map"]
    for case, reason in (("depleted", "insufficient_reserve"), ("late", "too_costly"), ("tie", "tie")):
        assert traces[case][-1]["reason"] == reason
        assert not any(t.get("selected") or t["debited"] for t in traces[case])


async def planned(path):
    start = datetime(2026, 1, 1, 14, tzinfo=UTC)
    async with AutonomousCore(path, clock=FixedClock(start)) as core:
        await Scheduler(core).begin(60, "UTC")
    at = await prepare(path, start, positive=True)
    clock = FixedClock(at + timedelta(minutes=59))
    async with AutonomousCore(path, clock=clock, room=environment(present=True)) as core:
        await Scheduler(core).step()
        await condition(core, reserve=0.36)
        clock.advance(minutes=1)
        with patch.object(VirtualRoom, "inspect", side_effect=AssertionError("premature observation")):
            plan = (await Scheduler(core).step())["competition"]
        assert plan["selected"] == "book" and not plan["debited"]
    clock.advance(minutes=1)
    return clock


async def test_failed_payment_restarts_once_and_no_hidden_layout_leaks(tmp_path):
    path = tmp_path / "recovery.db"
    clock = await planned(path)
    empty = environment(present=True).model_copy(update={"table": ("map",)})
    async with AutonomousCore(path, clock=clock, room=empty) as core:
        before = (await core._brain.homeostasis.load_state(core._scope)).energy.v_cognitive
        with patch.object(core._db, "log_tick", side_effect=RuntimeError("journal unavailable")):
            with pytest.raises(RuntimeError, match="journal unavailable"):
                await Scheduler(core).step()
        assert (await core._db.inspection("table23"))["competition"]["status"] == "planned"
        assert (await core._brain.homeostasis.load_state(core._scope)).energy.v_cognitive == before
    async with AutonomousCore(path, clock=clock, room=empty) as core:
        tick = await Scheduler(core).step()
        contest = tick["competition"]
        assert contest["selected"] == "book" and contest["observed"] is False
        assert contest["debited"] > 0 and not tick["retry"]["debited"]
        clock.advance(minutes=1)
        assert not (await Scheduler(core).step())["competition"]["debited"]
        entry = await core._db.inspection("table23")
        assert len(entry["competition"]["history"]) == 1 and not entry["retry"]["visits"]


@pytest.mark.parametrize("uid", ["nearby27", "history27-1-response", "early27"])
async def test_lost_source_cancels_selection_before_reopening_room(tmp_path, uid):
    path = tmp_path / "guard.db"
    clock = await planned(path)
    async with AutonomousCore(path, clock=clock, room=environment(present=True)) as core:
        async with core._db.turn():
            await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id=?", ("mock." + uid,)))
        with patch.object(VirtualRoom, "inspect", side_effect=AssertionError("stale plan executed")):
            tick = await Scheduler(core).step()
        assert tick["competition"]["status"] == "cancelled"
        assert not tick["competition"]["debited"] and not tick["retry"]["debited"]
