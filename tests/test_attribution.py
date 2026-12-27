"""A frozen prediction must distinguish contact size from changes while waiting."""

from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.clock import FixedClock


def start():
    return FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))


def scene(uid):
    return dict(type="lab_observation", id=uid, text="На столе письмо.", objects=["letter"])


def contact(uid, turns=1):
    return dict(type="lab_observation", id=uid + "-end", text="Контакт завершён.",
                consequence_of=uid, contact_turns=turns)


async def predict(core, clock):
    for uid in ("first", "second"):
        await core.process(scene(uid))
        clock.advance(minutes=1)
        await core.process(contact(uid))
    return (await core.process(scene("probe")))["anticipation"]


def check_breakdown(review):
    a = review["attribution"]
    assert a["status"] == "assessed"
    assert a["kind"] in {"aligned", "forecast", "circumstances", "mixed", "offsetting"}
    assert a["forecast_error"] == pytest.approx(a["reference_value"] - review["expected"], abs=1e-8)
    assert a["contact_effect"] == pytest.approx(a["replay_value"] - a["reference_value"], abs=1e-8)
    assert a["state_effect"] == pytest.approx(review["actual"] - a["replay_value"], abs=1e-8)
    total = a["forecast_error"] + a["contact_effect"] + a["state_effect"]
    assert total == pytest.approx(review["error"], abs=1e-8)
    gain = abs(review["baseline_error"]) - abs(review["error"])
    assert a["correction_gain"] == pytest.approx(gain, abs=1e-8)
    return a


async def test_only_later_contact_and_state_vary_across_matched_futures(tmp_path):
    forecasts, parts = [], {}
    for minutes, turns in ((1, 1), (720, 1), (1, 3), (720, 3)):
        clock, path = start(), tmp_path / f"future-{minutes}-{turns}.db"
        async with AutonomousCore(path, clock=clock) as core:
            forecast = await predict(core, clock)
            assert forecast["status"] == "predicted" and forecast["samples"] == 2
            assert forecast["reference"]["status"] == "ready" and not forecast.get("review")
            forecasts.append(forecast)

        clock.advance(minutes=minutes)
        outcome = contact("probe", turns)
        async with AutonomousCore(path, clock=clock) as core:
            response = await core.process(outcome)
            review = response["review"]
            assert review["expected"] == forecast["expected"]
            assert review["actual"] == response["valuation"]["value"]
            a = parts[minutes, turns] = check_breakdown(review)
            assert a["reference_value"] == forecast["reference"]["value"]
            assert a["delay_seconds"] == minutes * 60

        async with AutonomousCore(path, clock=clock) as core:
            assert (await core.process(outcome))["duplicate"]
            tick = await core.process(dict(type="tick", id="inspect"))
            assert tick["anticipation"]["review"] == review
            assert not tick["sent"]
            assert (await core.process(scene("next")))["anticipation"]["samples"] == 3

    assert all(f == forecasts[0] for f in forecasts)
    assert len({a["forecast_error"] for a in parts.values()}) == 1
    for turns in (1, 3):
        early, late = parts[1, turns], parts[720, turns]
        assert early["contact_effect"] == late["contact_effect"]
        assert early["state_effect"] != late["state_effect"]
    assert parts[1, 1]["contact_effect"] == 0
    assert parts[1, 3]["contact_effect"] != 0


async def test_gain_tracks_both_helpful_and_harmful_active_corrections(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "gain.db", clock=clock) as core:
        for i in range(1, 10):
            uid = f"trial-{i}"
            prediction = (await core.process(scene(uid)))["anticipation"]
            clock.advance(minutes=720 if i == 9 else 1)
            response = await core.process(contact(uid))
            if i >= 8:
                assert prediction["calibration"]["status"] == "active"
                gain = check_breakdown(response["review"])["correction_gain"]
                assert gain > 0 if i == 8 else gain < 0
            clock.advance(minutes=269)


@pytest.mark.parametrize("mode", ["manual", "lost"])
async def test_no_attribution_without_measured_contact_and_intact_history(tmp_path, mode):
    clock = start()
    async with AutonomousCore(tmp_path / f"{mode}.db", clock=clock) as core:
        assert (await predict(core, clock))["status"] == "predicted"
        if mode == "manual":
            event = dict(type="lab_observation", id="label", text="Оценка.",
                         consequence_of="probe", reaction="warmth", intensity=0.7)
        else:
            async with core._db.turn():
                await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id='mock.first'"))
            event = contact("probe")
        review = (await core.process(event))["review"]
        assert review["status"] == "unavailable"
        assert review.get("attribution", {}).get("status") in (None, "unknown")
        assert "forecast_error" not in review.get("attribution", {})


@pytest.mark.parametrize("legacy", [True, False])
async def test_never_fill_in_a_missing_reference_or_trust_a_modified_breakdown(tmp_path, legacy):
    import json

    clock = start()
    async with AutonomousCore(tmp_path / "verify.db", clock=clock) as core:
        await predict(core, clock)
        if legacy:
            async with core._db.turn():
                await core._db._run(lambda db: db.execute(
                    "UPDATE autonomous_events SET result=json_set(json_remove(result,'$.anticipation.reference',"
                    "'$.anticipation.periods'),'$.anticipation.model','contact.forecast.v1') WHERE id='probe'"
                ))
        comparison = (await core.process(contact("probe")))["review"]
        assert comparison["status"] == "compared"
        if legacy:
            assert comparison["attribution"] == {"status": "unknown"}
        else:
            assert comparison["attribution"]["status"] == "assessed"
            async with core._db.turn():
                def corrupt(db):
                    row = json.loads(db.execute("SELECT result FROM autonomous_events WHERE id='probe-end'").fetchone()[0])
                    row["review"]["attribution"]["contact_effect"] += 1
                    db.execute("UPDATE autonomous_events SET result=? WHERE id='probe-end'", (json.dumps(row),))
                await core._db._run(corrupt)
        tick = await core.process(dict(type="tick", id="inspect"))
        result = tick["anticipation"]["review"]
        assert result == (comparison if legacy else {"status": "unavailable"})
