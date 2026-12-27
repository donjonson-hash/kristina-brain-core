"""Selection, cost and local evidence must remain separate throughout a search."""
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore, mock
from kristina_brain.autonomous.experiment23 import absence, arrange, experiment
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.clock import FixedClock


def start():
    return FixedClock(datetime(2026, 1, 1, 14, tzinfo=UTC))


async def test_no_prompt_branches_separate_the_target_cost_and_result():
    cases = {row["case"]: row for row in await experiment()}
    assert cases["original"]["current"] is not None
    assert cases["original"]["current"] == cases["swapped"]["current"]
    last = {name: case["trace"][-1] for name, case in cases.items()}
    for name, case in cases.items():
        trace = case["trace"]
        assert case["new_events"] == int(name == "reappeared")
        assert not any(t["sent"] or (t["minute"] < 60 and t["debited"]) for t in trace)
        paid = [t for t in trace if t["debited"]]
        if name in ("original", "swapped", "no_trace", "continuous"):
            assert len(paid) == 1 and paid[0]["status"] == "searched"
            plan, = [t for t in trace if t["status"] == "planned"]
            assert plan["minute"] < paid[0]["minute"] and plan["subject"] == paid[0]["subject"]
            assert plan["spent"] == 0 and "place" not in plan
            assert paid[0]["reserve"] == pytest.approx(paid[0]["before"] - paid[0]["debited"])
            assert paid[0]["after"] == pytest.approx(paid[0]["reserve"])
            assert paid[0]["gain"] > paid[0]["cost"]
        else:
            assert not paid and not last[name]["spent"]
    assert last["original"]["subject"] == last["continuous"]["subject"] == "letter"
    assert last["original"]["place"] == last["continuous"]["place"] == "drawer"
    assert (last["swapped"]["subject"], last["swapped"]["place"]) == ("book", "shelf")
    assert last["no_trace"]["reason"] == "no_trace" and "place" not in last["no_trace"]
    assert last["visible"]["status"] == "idle"
    assert last["balanced"]["reason"] == "no_preference"
    assert last["weak"]["reason"] == "too_costly" and 0 < last["weak"]["gain"] < last["weak"]["cost"]
    assert last["depleted"]["reason"] == "insufficient_reserve"
    assert last["reappeared"]["status"] == "cancelled"


async def planned(core, clock):
    loop = Scheduler(core)
    await loop.begin(60, "UTC")
    await arrange(core, clock, "original")
    clock.advance(hours=1)
    for _ in range(4):
        row = await loop.step()
        clock.advance(minutes=1)
        if row["object_search"]["status"] == "planned":
            return loop
    pytest.fail("Missing search plan")


async def test_failed_tick_rolls_back_debit_and_checkpoint_then_restarts_once(tmp_path):
    path, clock = tmp_path / "world.db", start()
    async with AutonomousCore(path, clock=clock) as core:
        loop = await planned(core, clock)
        before = (await core._brain.homeostasis.load_state(core._scope)).energy.v_cognitive
        with patch.object(core._db, "log_tick", side_effect=RuntimeError("failed journal")):
            with pytest.raises(RuntimeError, match="failed journal"):
                await loop.step()
        assert (await core._db.object_search())["status"] == "planned"
        assert (await core._brain.homeostasis.load_state(core._scope)).energy.v_cognitive == before
    async with AutonomousCore(path, clock=clock) as core:
        tick = await Scheduler(core).step()
        assert tick["object_search"]["debited"] > 0
        assert (await core._brain.homeostasis.load_state(core._scope)).energy.v_cognitive == pytest.approx(
            tick["object_search"]["after"])
        assert (await core.process(absence()))["duplicate"]
        await core.process(absence("also-empty"))
        clock.advance(hours=2)
        assert not (await Scheduler(core).step())["object_search"]["debited"]


@pytest.mark.parametrize("damage", ["source", "place", "new_scene", "expired"])
async def test_revalidate_before_spending_and_never_invent_a_location(tmp_path, damage):
    clock = start()
    async with AutonomousCore(tmp_path / "guard.db", clock=clock) as core:
        loop = await planned(core, clock)
        if damage in ("source", "place"):
            uid = "mock.early23-letter" if damage == "place" else "mock.history21-1-response"
            async with core._db.turn():
                await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id=?", (uid,)))
        elif damage == "new_scene":
            await core.process(dict(type="lab_observation", id="again", text="Предмет.", objects=["letter"]))
        else:
            clock.advance(hours=24)
        view = (await loop.step())["object_search"]
        assert "place" not in view
        if damage == "place":
            assert view["reason"] == "no_trace" and view["debited"] > 0
        else:
            assert view["status"] in ("cancelled", "abstain") and not view["debited"]


def test_absence_cannot_supply_a_location_and_old_requests_keep_their_shape():
    assert "place" not in mock.parse.validate_python(absence()).journal_json()
    with pytest.raises(ValueError):
        mock.parse.validate_python(dict(absence(), place="drawer"))
