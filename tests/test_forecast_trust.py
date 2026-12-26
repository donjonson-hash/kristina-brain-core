"""Past errors affect willingness to rely on a forecast, never the observation itself."""
from copy import deepcopy
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore, forecast_trust
from kristina_brain.autonomous.experiment16 import experiment
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.clock import FixedClock


async def test_identical_states_diverge_only_after_verifiable_choice_errors():
    study, = await experiment()
    first, second = [row["result"] for row in study["common"]]
    assert first["trust"]["state"]["samples"] == 0
    assert first["trust"]["choice"]["level"] == "unknown"
    assert first["next_trust"] == second["trust"]
    assert second["next_trust"]["choice"]["level"] == "supported"
    observed = [row["result"] for row in study["observed"]]
    hidden = [row["result"] for row in study["unavailable"]]
    for a, b in zip(observed, hidden, strict=True):
        assert a["trust"]["state"] == b["trust"]["state"]
        assert a["next_trust"]["state"] == b["next_trust"]["state"]
        assert a["before"] == b["before"] and a["actual"] == b["actual"]
        assert a["predicted"] == b["predicted"]
    assert observed[0]["trust"] == hidden[0]["trust"] == second["next_trust"]
    for a, b in zip(observed[:2], hidden[:2], strict=True):
        assert a["choice"]["actual"] == "decline" and b["choice"]["cancelled"]
        assert b["trust"]["choice"] == b["next_trust"]["choice"]
    # The second challenge now belongs to another forecast bucket.
    assert observed[0]["next_trust"]["choice"]["misses"] == 1
    assert observed[1]["choice"]["predicted"] == "decline"
    assert observed[1]["trust"]["choice"]["samples"] == 0
    assert observed[2]["trust"]["choice"]["hits"] == 1
    assert hidden[2]["trust"]["choice"]["samples"] == 0
    assert observed[2]["choice"] == hidden[2]["choice"]
    assert not observed[2]["choice"]["plan"] and observed[2]["choice"]["actual"] == "consider"
    assert observed[2]["next_trust"]["choice"]["level"] == "mixed"
    assert hidden[2]["next_trust"]["choice"]["level"] == "unknown"
    assert observed[3]["next_trust"]["choice"]["level"] == "supported"
    assert observed[4]["revisit"] == "expected"


def test_repeated_false_negatives_reopen_only_the_matching_question():
    record = {}

    def issue(evening="decline", predicted="decline"):
        view = dict(choice=dict(evening=evening, predicted=predicted, plan=False))
        forecast_trust.freeze(record, view)
        return view

    for actual in ("consider", "wait", "consider"):
        view = issue()
        assert not view["choice"]["plan"]
        view["choice"].update(actual=actual, cancelled=False)
        view.update(error=dict(loneliness=0.1, v_cognitive=0.2), baseline_error=dict(loneliness=0.3, v_cognitive=0))
        forecast_trust.review(record, view)
    opened = issue()
    assert opened["choice"]["predicted"] == "decline" and opened["choice"]["plan"]
    assert opened["revisit"] == "open" and opened["trust"]["state"]["ties"] == 3
    assert not issue(evening="wait")["choice"]["plan"]
    assert not issue(predicted="wait")["choice"]["plan"]
    for _ in range(8):
        view = issue()
        view["choice"].update(actual="decline", cancelled=False)
        view.update(error=dict(loneliness=0, v_cognitive=0), baseline_error=dict(loneliness=0.2, v_cognitive=0))
        forecast_trust.review(record, view)
    assert issue()["trust"]["state"]["wins"] == issue()["trust"]["state"]["samples"] == 8
    assert issue()["trust"]["choice"]["hits"] == 3 and not issue()["choice"]["plan"]


async def test_upgrade_rollback_and_missing_sleep_do_not_fabricate_evidence(tmp_path):
    clock = FixedClock(datetime(2026, 1, 1, 22, tzinfo=UTC))
    path = tmp_path / "rollback.db"
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(3600, "UTC")
        for day in range(4):
            await loop.step()
            clock.advance(hours=1)
            await loop.step()
            if day == 3:
                break
            clock.advance(hours=8)
            await loop.step()
            clock.advance(hours=15)
        # Simulate a stage 15 evening already in flight during installation.
        async with loop.db.turn():
            record = await loop.db.outlook()
            del record["pending"]["view"]["trust"]
            await loop.db.save_outlook(record)
        await loop.finish()
    clock.advance(hours=8)
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(3600, "UTC")
        old = (await loop.step())["outlook"]
        assert old["status"] == "reviewed" and "next_trust" not in old
        clock.advance(hours=15)
        frozen = deepcopy((await loop.step())["outlook"])
        assert frozen["trust"]["state"]["samples"] == 0 and "choice" not in frozen["trust"]
        clock.advance(hours=1)
        await loop.step()
        clock.advance(hours=8)
        with patch.object(loop.db, "log_tick", side_effect=RuntimeError("interrupted")):
            with pytest.raises(RuntimeError, match="interrupted"):
                await loop.step()
        assert (await loop.db.outlook())["pending"]["view"] == frozen
        result = (await loop.step())["outlook"]
        assert result["trust"] == frozen["trust"] and result["next_trust"]["state"]["samples"] == 1
        assert await loop.step() is None
        clock.advance(hours=15)
        await loop.step()
        clock.advance(hours=9)
        assert (await loop.step())["outlook"]["status"] == "skipped"
        clock.advance(hours=15)
        assert (await loop.step())["outlook"]["trust"] == result["next_trust"]
