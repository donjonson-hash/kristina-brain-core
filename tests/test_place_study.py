"""An earlier observation can change a later plan without disclosing the new layout."""
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment23 import absence
from kristina_brain.autonomous.experiment24 import baseline, environment
from kristina_brain.autonomous.experiment25 import encounter, experiment
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.room import VirtualRoom
from kristina_brain.clock import FixedClock


async def test_reversal_rest_unseen_and_room_isolation():
    cases = {row["case"]: [r["trace"] for r in row["rounds"]] for row in await experiment()}
    moved = cases["moved"]
    returned = cases["returned"]
    second = moved[1][-1]["inspection"]
    assert second["spatial"] == dict(original="drawer", preferred="shelf", reason="observed",
                                     history=[dict(place="drawer", found=False), dict(place="shelf", found=True)])
    assert [v["place"] for v in second["visits"]] == ["shelf"]
    assert second["spent"] == moved[0][-1]["inspection"]["spent"] / 2
    first_read = next(i for i, t in enumerate(moved[1]) if t["inspection"]["debited"])
    assert moved[1][:first_read] == returned[1][:first_read]
    assert moved[1][first_read - 1]["inspection"]["next_place"] == "shelf"
    assert returned[1][first_read]["inspection"]["status"] == "miss"
    assert returned[1][-1]["inspection"]["status"] == "found"
    assert cases["returned_rest"][:2] == returned[:2]
    tired = returned[2][-1]["inspection"]
    rested = cases["returned_rest"][2][-1]["inspection"]
    assert tired["spatial"] == rested["spatial"]
    assert tired["spatial"]["preferred"] == "drawer" and len(tired["spatial"]["history"]) == 4
    assert tired["reason"] == "insufficient_reserve" and tired["visits"] == []
    assert rested["status"] == "found" and rested["visits"][0]["place"] == "drawer"
    for case in ("unseen", "other_room", "unchanged"):
        check = cases[case][1][-1]["inspection"]
        assert check["visits"][0]["place"] == "drawer"
        assert bool(check["spatial"]["history"]) == (case == "unchanged")
    for trace in cases["empty"][1:]:
        assert trace[-1]["inspection"]["spatial"]["preferred"] is None
        assert not any(t["inspection"]["debited"] or t["inspection"]["visits"] for t in trace)


@pytest.mark.parametrize("damage", ["signal", "observation", "room"])
async def test_previous_observation_rechecked_before_payment(tmp_path, damage):
    path, start = tmp_path / "lab.db", datetime(2026, 1, 1, 14, tzinfo=UTC)
    async with AutonomousCore(path, clock=FixedClock(start)) as core:
        await Scheduler(core).begin(60, "UTC")
    at = await baseline(path, start)
    room = environment("moved")
    await encounter(path, at, 1, room)
    clock = FixedClock(at + timedelta(minutes=70))
    async with AutonomousCore(path, clock=clock, room=room) as core:
        async with core._db.turn():
            # A genuine stage 24 record has no signal ID. Recover it through the scene and revision.
            original = await core._db.inspection("table23")
            original.pop("signal", None)
            await core._db.save_inspection("table23", original)
        await core.process(dict(id="new", type="lab_observation", text="Сцена.",
                                objects=["letter", "book"], place="table"))
        event = absence("gone-again")
        event["availability"]["event_id"] = "new"
        await core.process(event)
        clock.advance(hours=1)
        for _ in range(8):
            tick = await Scheduler(core).step()
            clock.advance(minutes=1)
            if tick["inspection"]["status"] == "planned":
                break
        assert tick["inspection"]["next_place"] == "shelf"
        async with core._db.turn():
            if damage == "signal":
                await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id='mock.empty23'"))
            elif damage == "observation":
                original["visits"][-1]["seen"] = []
                await core._db.save_inspection("table23", original)
            else:
                room = room.model_copy(update={"room_id": "unrelated"})
    async with AutonomousCore(path, clock=clock, room=room) as core:
        with patch.object(VirtualRoom, "inspect", side_effect=AssertionError("stale plan opened")):
            check = (await Scheduler(core).step())["inspection"]
        assert check["status"] == "cancelled" and not check["debited"] and not check["visits"]
