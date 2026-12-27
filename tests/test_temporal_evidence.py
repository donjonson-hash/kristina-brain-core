"""A temporal feature must transfer to future checks and must not overwrite the raw prediction."""
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore, conditions, timing
from kristina_brain.autonomous.experiment18 import experiment
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.clock import FixedClock


async def test_equal_counts_transfer_order_and_reveal_an_age_counterexample():
    phase, age = await experiment()
    for study, feature in ((phase, "after_fraction"), (age, "age_minutes")):
        trace = [row["result"] for row in study["trace"]]
        assert "timing" not in study["forecast"]
        for kind in ("state", "choice"):
            fit = trace[7]["next_timing"][kind]
            assert fit["feature"] == feature and fit["status"] == "testing" and fit["checks"] == 0
            for i, wake in enumerate(trace[8:]):
                before = wake["timing"]
                assert before[kind]["status"] == "testing" and "revisit" not in before
                assert before[kind]["checks"] == i and before[kind]["estimates"] == fit["estimates"]
            assert trace[-1]["next_timing"][kind]["status"] == "active"
        for trial in study["trials"]:
            wake = trial["result"]
            assert wake["timing"]["observations"] == study["count"]
            assert wake["predicted"] == study["forecast"]["predicted"]
            assert wake["timing"]["choice"] == trace[-1]["next_timing"]["choice"]

    post, pre = (t["result"] for t in phase["trials"][:2])
    assert post["timing"]["age_minutes"] == pre["timing"]["age_minutes"]
    assert post["context_check"] == pre["context_check"]
    assert "revisit" not in post["timing"] and "revisit" not in pre["timing"]
    assert pre["timing"]["predictions"]["choice"]["estimate"] < 0.5 <= post["timing"]["predictions"]["choice"]["estimate"]
    assert post["choice"]["actual"] == "decline" and pre["choice"]["actual"] == "wait"
    earlier, later, shifted = (t["result"] for t in age["trials"][:3])
    assert earlier["choice"]["actual"] == "decline" and later["choice"]["actual"] == "wait"
    assert earlier["timing"]["age_minutes"] == shifted["timing"]["age_minutes"]
    assert earlier["next_timing"]["choice"]["status"] == "active"
    assert shifted["choice"]["actual"] == "wait" and shifted["next_timing"]["choice"]["status"] == "rejected"


async def test_equal_timestamps_use_commit_order_across_restart_and_retry(tmp_path):
    path = tmp_path / "timing.db"
    clock = FixedClock(datetime(2026, 1, 1, 22, tzinfo=UTC))
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(3600, "UTC")
        for _ in range(3):
            await loop.step()
            clock.advance(hours=1)
            await loop.step()
            clock.advance(hours=8)
            await loop.step()
            clock.advance(hours=15)
        await loop.step()
        clock.advance(hours=1)
        event = dict(id="first", type="lab_observation", text="Сигнал.", reaction="neutral", intensity=0.0)
        await core.process(event)
        assert (await loop.step())["sleep"]
        await loop.finish()
    async with AutonomousCore(path, clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(3600, "UTC")
        event["id"] = "second"
        await core.process(event)
        assert (await core.process(event))["duplicate"]
        clock.advance(hours=8, minutes=45)
        old = await core._db.outlook()
        del old["pending"]["timing_version"]
        assert await timing.before_wake(core._db, old, clock.now_utc(), dict(observations=2)) is None
        with patch.object(loop.db, "log_tick", side_effect=RuntimeError("interrupted")):
            with pytest.raises(RuntimeError, match="interrupted"):
                await loop.step()
        assert "timing_groups" not in await core._db.outlook()
        wake = (await loop.step())["outlook"]
        assert wake["timing"]["age_minutes"] == 525
        assert wake["timing"]["observations"] == 2 and wake["timing"]["after_sleep"] == 1
        assert wake["next_timing"]["state"]["samples"] == 1
        clock.advance(hours=14, minutes=15)
        await loop.step()
        clock.advance(hours=1)
        await loop.step()
        clock.advance(hours=8)
        assert "timing" not in (await loop.step())["outlook"]
        assert len((await loop.db.outlook())["timing_groups"]["2"]["state"]["rows"]) == 1


def test_ties_and_a_better_existing_rule_block_adoption():
    rows = [dict(after_fraction=float(i >= 4), age_minutes=i, loss=float(i >= 4)) for i in range(8)]
    assert conditions._fit(rows, timing.FEATURES)["status"] == "ambiguous"
    for r in rows:
        r["age_minutes"] = 5
    rule = conditions._fit(rows, timing.FEATURES)
    model = {}
    for side in (0, 1, 0, 1):
        prediction = dict(side=side, estimate=rule["estimates"][side], pooled=rule["pooled"], reference=float(side))
        conditions._advance(model, rule, {}, prediction, float(side), candidates_for_split=timing.FEATURES)
        rule = model["rule"]
    assert rule["status"] == "rejected"


def test_cancelled_choices_and_different_counts_do_not_pool():
    record = {}
    for n in range(1, timing.MAX_GROUPS + 2):
        snapshot = dict(observations=n, after_sleep=n, age_minutes=2, state=conditions._fit([]),
                        choice=conditions._fit([]))
        view = dict(error=dict(v_cognitive=0.1, loneliness=0.2),
                    choice=dict(evening="decline", predicted="consider", cancelled=True))
        timing.review(record, view, snapshot)
        assert view["next_timing"]["state"]["samples"] == 1
        assert view["next_timing"]["choice"]["samples"] == 0
    assert len(record["timing_groups"]) == timing.MAX_GROUPS and "1" not in record["timing_groups"]
