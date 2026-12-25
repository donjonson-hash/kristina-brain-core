"""Linked outcomes must be independent, verifiable, prospective and reversible."""
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment09 import contact
from kristina_brain.autonomous.experiment20 import _meet, experiment
from kristina_brain.clock import FixedClock
from kristina_brain.emotions import FAST_STATE_KEYS


def response(uid="response", outcome="a-result"):
    return dict(id=uid, type="lab_observation", text="Отклик.", experience_of=outcome,
                reaction="curiosity", intensity=1.0)


async def test_equal_cost_opposite_recurrence_and_balanced_control():
    direct, inverse, control = [case["trace"] for case in await experiment()]
    assert len({row["cost"] for row in direct + inverse + control}) == 1
    for a, b, c in zip(direct, inverse, control, strict=True):
        assert a["delta"] == b["delta"] == c["delta"]
        assert not any(a["immediate"].values()) and a["delta"]["loneliness"] == 0
        assert a["value"] == -a["cost"] < 0
        assert c["prediction"] is None
    for rows, estimates in ((direct, [0.1, 0.9]), (inverse, [0.9, 0.1])):
        assert not any(row["prediction"] for row in rows[:8])
        assert rows[7]["rule"]["feature"] == "curiosity"
        assert rows[7]["rule"]["estimates"] == estimates
        assert rows[7]["rule"]["threshold"] == pytest.approx(0.02)
        for row in rows[8:12]:
            pred = row["prediction"]
            assert row["prior"]["status"] == "testing"
            assert (row["same"] - pred["estimate"]) ** 2 < (row["same"] - pred["pooled"]) ** 2
        assert rows[11]["rule"]["status"] == rows[12]["prior"]["status"] == "active"
        assert rows[12]["rule"]["status"] == "rejected"


async def test_open_prediction_survives_restart_silence_zero_and_rollback(tmp_path):
    path = tmp_path / "world.db"
    clock = FixedClock(datetime(2026, 1, 1, 14, tzinfo=UTC))
    async with AutonomousCore(path, clock=clock) as core:
        result = await _meet(core, "a", "letter")
        issued = (await core.process(response()))["experience"]
        assert set(issued["delta"]) == set(FAST_STATE_KEYS)
        assert issued["immediate"]["loneliness"] == -0.04
        assert issued["delta"]["loneliness"] == -0.12 and issued["delta"]["creativity"] == 0.07
        assert (await core.process(response()))["duplicate"]
        with pytest.raises(ValueError):
            await core.process(response("another"))
        assert (await core._db.affect_event("a-result"))["valuation"] == result["valuation"]
    clock.advance(hours=3)
    async with AutonomousCore(path, clock=clock) as core:
        await core.process(dict(id="z", type="lab_observation", text="Z", objects=["book"]))
        assert "experience" not in await core.process(contact("z", 0))
        with pytest.raises(ValueError):
            await core.process(response("zero", "z-result"))
        tick = await core.process(dict(id="beat", type="tick"))
        view = tick["experience"]
        assert view["status"] == "pending" and view["same"] is None and not tick["sent"]
        assert not {"signal", "subject", "outcome"} & view.keys()
        await core.process(dict(id="b", type="lab_observation", text="B", objects=["book"]))
        with patch.object(core._db, "save", side_effect=RuntimeError("interrupted")):
            with pytest.raises(RuntimeError):
                await core.process(contact("b", 1))
        assert (await core._db.affect_event("response"))["experience"] == issued
        settled = (await core.process(contact("b", 1)))["experience"]
        assert settled["same"] is False and settled["samples"] == 1
        assert (await core.process(contact("b", 1)))["duplicate"]
        assert (await core.process(response("other-book", "b-result")))["experience"]["samples"] == 0
        await _meet(core, "c", "letter")
        assert (await core.process(response("second-letter", "c-result")))["experience"]["samples"] == 1


async def test_reject_unrelated_late_or_overlapping_evidence(tmp_path):
    clock = FixedClock(datetime(2026, 1, 1, 14, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "guard.db", clock=clock) as core:
        await core.process(dict(id="early", type="lab_observation", text="X", objects=["other"]))
        await _meet(core, "a", "letter")
        before = await core._db.totals()
        for extra in (dict(experience_of="missing"), dict(cues=["x"]), dict(consequence_of="early"),
                      dict(objects=["other"]), dict(expectation="lab.test"), dict(reaction="neutral")):
            with pytest.raises(ValueError):
                await core.process(dict(response(), **extra))
        assert await core._db.totals() == before
        await core.process(response())
        assert (await core.process(contact("early", 1)))["experience"]["status"] == "discarded"
        assert "experience" not in await _meet(core, "b", "letter")
        clock.advance(seconds=301)
        with pytest.raises(ValueError):
            await core.process(response("late", "b-result"))
        await _meet(core, "c", "letter")
        assert (await core.process(response("valid", "c-result")))["experience"]["samples"] == 0
        async with core._db.turn():
            await core._db._run(lambda db: db.execute(
                """UPDATE autonomous_sources SET body=json_set(body,'$.experience_of','a-result')
                   WHERE id='mock.valid'"""))
        assert (await _meet(core, "d", "letter"))["experience"]["status"] == "discarded"
