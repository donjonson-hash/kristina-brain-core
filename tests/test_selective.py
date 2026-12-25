"""Elapsed time can switch a pending estimate. Closed encounters keep the observed interval."""

from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.clock import FixedClock


def scene(uid):
    return dict(type="lab_observation", id=uid, text="На столе письмо.", objects=["letter"])


def contact(uid, turns):
    return dict(type="lab_observation", id=uid + "-end", text="Встреча завершена.",
                consequence_of=uid, contact_turns=turns)


async def prepare(core, clock, *, sparse=False):
    # Include observations at the boundary itself as well as immediately before it.
    events = [("a", 1920, 1), ("b", 3840, 3), ("c", 3839, 1), ("d", 7200, 3)]
    for uid, delay, turns in events[:3 if sparse else 4]:
        await core.process(scene(uid))
        clock.advance(seconds=delay)
        result = await core.process(contact(uid, turns))
        assert result["valuation"]["status"] == "measured"
    return (await core.process(scene("probe")))["anticipation"]


async def inspect_tick(core, uid):
    tick = await core.process(dict(type="tick", id=uid))
    assert not tick["sent"]
    return tick["anticipation"]


async def test_elapsed_time_switches_only_the_open_scene_and_never_rewrites_a_closed_choice(tmp_path):
    futures = []
    for delay, turns, period in ((3839, 3, "m32"), (3840, 1, "m64")):
        path = tmp_path / f"{delay}.db"
        clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
        async with AutonomousCore(path, clock=clock) as core:
            forecast = await prepare(core, clock)
            groups = forecast["periods"]
            assert set(groups) == {"m32", "m64"}
            assert groups["m32"]["samples"] == groups["m64"]["samples"] == 2
            assert groups["m32"]["expected"] != groups["m64"]["expected"]
            clock.advance(seconds=3839)
            before = await inspect_tick(core, "before")
            early = before["selection"]
            assert not early["closed"] and early["period"] == "m32"
            assert early["samples"] == 2 and early["total"] == 4
            assert (early["from_minutes"], early["until_minutes"]) == (32, 64)
            assert early["expected"] == groups["m32"]["expected"]
            assert not before.get("review")
            futures.append((forecast, early))

        clock.advance(seconds=delay - 3839)
        async with AutonomousCore(path, clock=clock) as core:
            pending = await inspect_tick(core, "pending")
            chosen = pending["selection"]
            assert not chosen["closed"] and chosen["period"] == period
            bounds = (32, 64) if delay == 3839 else (64, 128)
            assert (chosen["from_minutes"], chosen["until_minutes"]) == bounds
            assert chosen["expected"] == groups[period]["expected"]
            assert pending["expected"] == forecast["expected"]
            # Deliberately invert the learned contact lengths. The outcome cannot pick the branch.
            event = contact("probe", turns)
            review = (await core.process(event))["review"]
            assert review["expected"] == forecast["expected"]

        clock.advance(hours=2)
        async with AutonomousCore(path, clock=clock) as core:
            assert (await core.process(event))["duplicate"]
            past = await inspect_tick(core, "past")
            closed = past["selection"]
            assert closed["closed"] and closed["period"] == period
            assert closed["expected"] == chosen["expected"]
            assert past["review"] == review
            updated = (await core.process(scene("next")))["anticipation"]["periods"]
            assert sum(group["samples"] for group in updated.values()) == 5
            assert updated[period]["samples"] == 3
    assert futures[0] == futures[1]


async def test_single_late_measurement_cannot_borrow_a_near_prediction_or_lost_history(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "sparse.db", clock=clock) as core:
        forecast = await prepare(core, clock, sparse=True)
        assert forecast["periods"]["m32"]["status"] == "predicted"
        clock.advance(minutes=64)
        late = (await inspect_tick(core, "waiting"))["selection"]
        assert late["period"] == "m64" and late["samples"] == 1 and late["total"] == 3
        assert late["status"] == "insufficient" and late["decision"] == "wait"
        assert "expected" not in late
        clock.advance(minutes=720 - 64)
        distant = (await inspect_tick(core, "distant"))["selection"]
        assert distant["period"] == "m512" and distant["samples"] == 0 and distant["total"] == 3
        assert distant["decision"] == "wait" and "expected" not in distant
        async with core._db.turn():
            await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id='mock.b-end'"))
        broken = await inspect_tick(core, "missing")
        assert broken["status"] == "unavailable"
        assert "expected" not in broken.get("selection", {})


async def test_only_the_failed_period_loses_its_correction():
    from kristina_brain.autonomous.experiment12 import experiment

    history, brief, unknown, late, no_turns = await experiment()
    groups = history["forecast"]["periods"]
    early_offset = groups["m0"]["calibration"]["offset"]
    late_offset = groups["m512"]["calibration"]["offset"]
    assert early_offset < 0 < late_offset
    assert late["ticks"] == no_turns["ticks"]
    assert brief["ticks"] == late["ticks"][:1]
    assert unknown["ticks"] == late["ticks"][:2]
    assert [step["decision"] for step in late["ticks"]] == ["wait", "wait", "consider"]
    assert "expected" not in unknown["review"]["period_score"]
    for branch in (brief, unknown, late, no_turns):
        assert branch["returned"]["period"] == "m0"
        assert branch["returned"]["offset"] == early_offset
        assert branch["review"]["expected"] == history["forecast"]["expected"]
    for branch in (brief, late):
        assert abs(branch["review"]["period_score"]["error"]) < abs(branch["review"]["error"])
        assert branch["next_offsets"]["m512"] == late_offset
    assert abs(no_turns["review"]["period_score"]["error"]) > abs(no_turns["review"]["error"])
    assert no_turns["next_offsets"]["m512"] == 0


async def test_missing_periods_are_accepted_only_for_a_legacy_forecast(tmp_path):
    for legacy in (True, False):
        clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
        async with AutonomousCore(tmp_path / f"{legacy}.db", clock=clock) as core:
            await prepare(core, clock)
            async with core._db.turn():
                await core._db._run(lambda db: db.execute(
                    "UPDATE autonomous_events SET result=json_remove(result,'$.anticipation.periods') WHERE id='probe'"
                ))
                if legacy:
                    await core._db._run(lambda db: db.execute(
                        "UPDATE autonomous_events SET result=json_set(result,'$.anticipation.model','contact.forecast.v1')"
                        " WHERE id='probe'"
                    ))
            review = (await core.process(contact("probe", 1)))["review"]
            assert review["status"] == ("compared" if legacy else "unavailable")
            assert "period_score" not in review
            assert "selection" not in await inspect_tick(core, "inspect")
