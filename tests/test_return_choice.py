"""History assignment, presentation order, recency and missing evidence are separate controls."""
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment21 import experiment, prepare
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.clock import FixedClock

PROBE = dict(id="probe", type="lab_observation", text="Предметы.", objects=["letter", "book"])


async def test_only_reassigning_history_reverses_the_decision():
    rows = await experiment()
    expected = dict(original="letter", swapped="book", balanced=None, unlinked=None, adverse=None)
    expected.update({"earlier-letter": "letter", "earlier-book": "book"})
    for case, target in expected.items():
        a, b = [r for r in rows if r["case"] == case]
        assert a["objects"] == b["objects"][::-1]
        assert a["current"] == b["current"] and a["history"] == b["history"]
        for row in (a, b):
            assert row["selected"] == target and row["working"] == int(target is not None)
            assert not row["sent"] and row["scores"][0] == row["scores"][1] < 0
            if case.startswith("earlier"):
                assert row["history"][-1]["subject"] != target
    for original, swapped in (("original", "swapped"), ("earlier-letter", "earlier-book")):
        a, b = [next(row for row in rows if row["case"] == k) for k in (original, swapped)]
        assert a["current"] == b["current"]
        for x, y in zip(a["history"], b["history"], strict=True):
            assert x["subject"] != y["subject"] and dict(x, subject=y["subject"]) == y
    assert all(r["current"] == rows[0]["current"] for r in rows if r["case"] in ("balanced", "unlinked"))
    assert all(r["comparison"] is None for r in rows if r["case"] == "unlinked")


async def test_return_owns_one_private_slot_once_even_after_rollback_and_restart(tmp_path):
    path = tmp_path / "once.db"
    clock = FixedClock(datetime(2026, 1, 1, 14, tzinfo=UTC))
    async with AutonomousCore(path, clock=clock) as core:
        scheduler = Scheduler(core)
        await scheduler.begin(60, "UTC")
        await prepare(core, clock, "original")
        await core.process(PROBE)
        assert (await scheduler.step())["significance"]["status"] == "defer"
        clock.advance(hours=1)
        with patch.object(core._db, "log_tick", side_effect=RuntimeError("interrupt")):
            with pytest.raises(RuntimeError):
                await scheduler.step()
        assert (await core._db.object_scene("probe"))["decision"] is None
        tick = await scheduler.step()
        decision = tick["significance"]
        assert decision["changed"] and decision["reason"] == "return_gain"
        assert tick["synaptic"]["selected"]["object_id"] == decision["selected"] == "letter"
        assert tick["synaptic"]["selected"]["score"] > 0
        assert not await core._db.private_intentions() and not tick["sent"]
    async with AutonomousCore(path, clock=clock) as core:
        assert (await core.process(PROBE))["duplicate"]
        clock.advance(minutes=1)
        again = await Scheduler(core).step()
        assert again["significance"] == dict(decision, changed=False)
        assert not again["sent"] and not again["synaptic"]["selected"]


@pytest.mark.parametrize("damage", ["missing", "altered"])
async def test_one_bad_link_cannot_make_the_other_candidate_win(tmp_path, damage):
    clock = FixedClock(datetime(2026, 1, 1, 14, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "broken.db", clock=clock) as core:
        await prepare(core, clock, "original")
        await core.process(PROBE)
        async with core._db.turn():
            if damage == "missing":
                await core._db._run(lambda db: db.execute(
                    "DELETE FROM autonomous_sources WHERE id='mock.history21-2-response'"))
            else:
                await core._db._run(lambda db: db.execute(
                    """UPDATE autonomous_events SET result=json_set(result,'$.experience.delta.curiosity',0.8)
                       WHERE id='history21-2-response'"""))
        clock.advance(hours=1)
        row = await core.process(dict(type="tick", id="decision"))
        assert not row["sent"] and not row["significance"]["selected"]
        assert "return_choice" not in row["significance"]
