"""A pending social window must not occupy or train an offline world."""
from datetime import UTC, datetime, timedelta

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.experiment24 import _copy
from kristina_brain.autonomous.experiment27 import prepare
from kristina_brain.autonomous.experiment28 import library, round_of_choices
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.clock import FixedClock


async def test_reading_and_sleep_with_and_without_an_unanswered_delivery(tmp_path):
    start = datetime(2026, 1, 1, 14, tzinfo=UTC)
    base = tmp_path / "initial.db"
    async with AutonomousCore(base, clock=FixedClock(start)) as core:
        await Scheduler(core).begin(60, "UTC")
    at = await prepare(base, start, positive=True)
    traces = []
    for delivered in (False, True):
        path = tmp_path / f"arm-{delivered}.db"
        _copy(base, path)
        clock = FixedClock(at)
        async with AutonomousCore(path, clock=clock) as core:
            if delivered:
                # Simulated transport receipt only. No text is sent.
                await core._brain.record_external_proactive(core._scope, delivery_id="lab-receipt")
        trace = await round_of_choices(path, at, library("discovery"))
        assert any(t["content"].get("changed") for t in trace)
        clock.set_utc(at.replace(hour=23, minute=30))
        async with AutonomousCore(path, clock=clock) as core:
            loop = Scheduler(core)
            night = await loop.step()
            assert night["sleep"] and not night["sent"]
            clock.set_utc(at + timedelta(hours=15))
            morning = await loop.step()
            assert not morning["sent"]
            status = await core._brain.get_learning_status(core._scope)
            assert status["pending_outcomes"] == 0 and status["outreach_multiplier"] == 1.0
            assert [o["outcome"] for o in status["recent_outcomes"]] == (["no_reply_in_window"] if delivered else [])
            traces.append((trace, night["emotions"], morning["emotions"], morning["rails"]))
    assert traces[0] == traces[1]


async def test_new_observations_can_reopen_a_planned_review_without_inventing_one():
    """Hold the evening plan fixed. Vary evidence count and then timing alone."""
    from unittest.mock import AsyncMock

    from kristina_brain.autonomous import conditions, timing

    now = datetime(2026, 1, 2, 7, tzinfo=UTC)
    count_rule = dict(status="active", feature="observations", threshold=8, estimates=[0.1, 0.9], pooled=0.3)
    time_rule = dict(count_rule, feature="after_fraction", threshold=0.5)
    view = dict(target=now.isoformat(), at=(now - timedelta(hours=9)).isoformat(),
                before={}, conditions={"choice": count_rule}, revisit="expected",
                choice={"evening": "decline", "predicted": "consider", "plan": True})
    record = dict(pending=dict(view=view, cursor=1, sleep_cursor=2, timing_version=timing.VERSION),
                  timing_groups={"8": {"decline/consider": {"rule": time_rule}}})
    db = AsyncMock()
    db.observation_count.return_value = 9
    assert (await conditions.before_wake(db, record, now))["revisit"] == "open"
    db.observation_count.return_value = 8
    check = await conditions.before_wake(db, record, now)
    assert check["revisit"] == "expected"
    for after, expected in [(3, "expected"), (6, "open")]:
        db.observation_timing.return_value = (8, after, (now - timedelta(minutes=30)).isoformat())
        result = await timing.before_wake(db, record, now, check)
        assert result["revisit"] == expected
        assert check["revisit"] == view["revisit"] == "expected"
