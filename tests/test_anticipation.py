"""Only prior measured contacts can support a forecast of the next encounter."""

from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.clock import FixedClock


def start():
    return FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))


def scene(uid, subject="letter"):
    return dict(type="lab_observation", id=uid, text="На столе предмет.", objects=[subject])


def result(uid, origin, turns):
    return dict(type="lab_observation", id=uid, text="Встреча завершена.", consequence_of=origin, contact_turns=turns)


async def train(core):
    for uid in ("first", "second"):
        await core.process(scene(uid))
        await core.process(result(uid + "-result", uid, 1))


async def test_history_is_object_specific_and_zero_turns_are_real_evidence(tmp_path):
    async with AutonomousCore(tmp_path / "cold.db", clock=start()) as core:
        cold = (await core.process(scene("first")))["anticipation"]
        assert cold["status"] == "insufficient" and cold["samples"] == 0
        assert cold["decision"] == "wait" and cold.get("expected") is None
        await core.process(dict(type="lab_observation", id="label", text="Ручная оценка.",
                                consequence_of="first", reaction="warmth", intensity=0.8))
        await core.process(scene("other", "box"))
        await core.process(result("elsewhere", "other", 1))
        await core.process(scene("zero"))
        zero = result("none", "zero", 0)
        await core.process(zero)
        assert (await core.process(zero))["duplicate"]
        one = (await core.process(scene("next")))["anticipation"]
        assert one["status"] == "insufficient" and one["samples"] == 1
        assert one.get("expected") is None
        await core.process(result("reply", "next", 1))
        two = (await core.process(scene("probe")))["anticipation"]
        assert two["status"] == "predicted" and two["samples"] == 2
        assert two["low"] <= 0 <= two["high"]
        assert two["low"] <= two["expected"] <= two["high"]


async def test_prediction_precedes_divergent_futures_and_is_not_rewritten_on_restart(tmp_path):
    forecasts, outcomes = [], []
    for future in (0, 5):
        clock, path = start(), tmp_path / f"future-{future}.db"
        async with AutonomousCore(path, clock=clock) as core:
            await train(core)
            forecast = (await core.process(scene("probe")))["anticipation"]
            assert forecast["status"] == "predicted" and forecast["samples"] == 2
            assert forecast["object_id"] == "letter" and forecast["event_id"] == "probe"
            assert not forecast.get("review")
            forecasts.append(forecast)
        clock.advance(minutes=2)
        async with AutonomousCore(path, clock=clock) as core:
            assert (await core.process(scene("probe")))["duplicate"]
            contact = result("answer", "probe", future)
            response = await core.process(contact)
            review = response["review"]
            assert review["status"] == "compared"
            assert review["at"] > forecast["at"]
            assert review["expected"] == forecast["expected"]
            assert review["actual"] == response["valuation"]["value"]
            assert review["error"] == pytest.approx(review["actual"] - forecast["expected"], abs=1e-8)
            outcomes.append(review["actual"])
        async with AutonomousCore(path, clock=clock) as core:
            assert (await core.process(contact))["duplicate"]
            with pytest.raises(ValueError):
                await core.process(result("second-answer", "probe", 2))
            tick = await core.process(dict(type="tick", id="read"))
            trace = tick["anticipation"]
            assert trace["expected"] == forecast["expected"] and trace["review"] == review
            assert not tick["sent"] and not await core._db.private_intentions()
            later = (await core.process(scene("later")))["anticipation"]
            assert later["samples"] == 3
    assert forecasts[0] == forecasts[1]
    assert outcomes[0] == 0 and outcomes[1] != 0


async def test_delayed_outcome_does_not_close_a_newer_scene_of_the_same_object(tmp_path):
    async with AutonomousCore(tmp_path / "links.db", clock=start()) as core:
        await train(core)
        older = (await core.process(scene("old")))["anticipation"]
        newer = (await core.process(scene("new")))["anticipation"]
        assert older["samples"] == newer["samples"] == 2
        late = await core.process(result("late", "old", 0))
        assert late["review"]["expected"] == older["expected"]
        pending = (await core.process(dict(type="tick", id="check")))["anticipation"]
        assert pending["event_id"] == "new" and not pending.get("review")
        current = await core.process(result("now", "new", 2))
        assert current["review"]["expected"] == newer["expected"]
        assert current["review"]["actual"] == current["valuation"]["value"]


@pytest.mark.parametrize("lost", ["first", "first-result"])
async def test_missing_original_prevents_forecasting_from_a_partial_history(tmp_path, lost):
    async with AutonomousCore(tmp_path / "lost.db", clock=start()) as core:
        await train(core)
        await core.process(scene("third"))
        await core.process(result("third-result", "third", 1))
        async with core._db.turn():
            await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id=?", ("mock." + lost,)))
        unavailable = (await core.process(scene("probe")))["anticipation"]
        assert unavailable["status"] == "unavailable" and unavailable.get("expected") is None


async def test_surprise_changes_next_decision_with_the_same_present_needs(tmp_path):
    forecasts = []
    for future in (1, 8):
        clock = start()
        async with AutonomousCore(tmp_path / f"surprise-{future}.db", clock=clock) as core:
            await train(core)
            clock.advance(hours=12)
            prior = (await core.process(scene("third")))["anticipation"]
            assert prior["decision"] == "consider"
            clock.advance(minutes=1)
            review = (await core.process(result("later", "third", future)))["review"]
            assert (review["actual"] > 0) == (future == 1)
            # Control for fatigue. Only the historical trajectories should differ.
            fast = await core._db.load_fast_state(core._scope)
            fast["state"]["loneliness"] = 0.33
            await core._db.save_fast_state_atomic(core._scope, fast)
            hm = await core._brain.homeostasis.load_state(core._scope)
            hm.energy.v_cognitive = 0.70
            await core._brain.homeostasis.save_state(core._scope, hm)
            forecasts.append((await core.process(scene("fourth")))["anticipation"])
    normal, surprise = forecasts
    assert normal["state"] == surprise["state"] and normal["samples"] == surprise["samples"] == 3
    assert normal["decision"] == "consider"
    assert surprise["low"] < 0 < surprise["high"] and surprise["decision"] == "wait"


async def test_lost_basis_after_prediction_and_unmeasured_outcomes_are_not_scored(tmp_path):
    for mode in ("lost", "manual"):
        async with AutonomousCore(tmp_path / f"{mode}.db", clock=start()) as core:
            await train(core)
            assert (await core.process(scene("probe")))["anticipation"]["status"] == "predicted"
            if mode == "lost":
                async with core._db.turn():
                    await core._db._run(lambda db: db.execute("DELETE FROM autonomous_sources WHERE id='mock.first'"))
                event = result("outcome", "probe", 1)
            else:
                event = dict(type="lab_observation", id="outcome", consequence_of="probe",
                             text="Этикетка", reaction="warmth", intensity=0.7)
            review = (await core.process(event))["review"]
            assert review["status"] == "unavailable" and "error" not in review


async def test_night_waits_without_creating_an_outcome(tmp_path):
    clock = start()
    async with AutonomousCore(tmp_path / "night.db", clock=clock) as core:
        await train(core)
        clock.advance(hours=15)
        row = (await core.process(scene("probe")))["anticipation"]
        assert row["status"] == "predicted" and row["decision"] == "wait" and row["night"]
        tick = await core.process(dict(type="tick", id="night"))
        assert not tick["sent"] and not tick["anticipation"].get("review")
        assert tick["anticipation"]["samples"] == 2
