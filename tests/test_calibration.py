"""Private calibration must earn adoption on later outcomes and remain reversible."""

from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.clock import FixedClock


def start():
    return FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))


async def control_state(core, loneliness):
    # Isolate the effect of the error history from depletion between trials.
    raw = await core._db.load_fast_state(core._scope)
    raw["state"]["loneliness"] = loneliness
    await core._db.save_fast_state_atomic(core._scope, raw)
    hm = await core._brain.homeostasis.load_state(core._scope)
    hm.energy.v_cognitive = 0.70
    await core._brain.homeostasis.save_state(core._scope, hm)


async def present(core, uid, subject="letter", loneliness=0.33):
    if await core._db.load_fast_state(core._scope):
        await control_state(core, loneliness)
    row = await core.process(dict(type="lab_observation", id=uid, text="Предмет.", objects=[subject]))
    return row["anticipation"]


def answer(uid):
    return dict(type="lab_observation", id=uid + "-end", text="Контакт.", consequence_of=uid, contact_turns=1)


async def train(core):
    for i in range(1, 6):
        uid = f"train-{i}"
        prediction = await present(core, uid)
        if i >= 3:
            cal = prediction["calibration"]
            assert cal["status"] == "collecting" and cal["offset"] == 0
        await core.process(answer(uid))


async def test_candidate_survives_restart_but_duplicate_outcome_never_counts_as_second_check(tmp_path):
    path, clock = tmp_path / "restart.db", start()
    async with AutonomousCore(path, clock=clock) as core:
        await train(core)
        first = await present(core, "trial-1")
        cal = first["calibration"]
        assert cal["status"] == "testing" and cal["candidate"] < 0
        assert cal["offset"] == 0 and first["expected"] == cal["baseline"]
        review = (await core.process(answer("trial-1")))["review"]
        assert review["error"] == review["baseline_error"]
        assert abs(review["candidate_error"]) < abs(review["baseline_error"])

    async with AutonomousCore(path, clock=clock) as core:
        assert (await core.process(answer("trial-1")))["duplicate"]
        second = await present(core, "trial-2")
        trial = second["calibration"]
        assert trial["status"] == "testing" and trial["offset"] == 0
        assert trial["candidate"] == cal["candidate"] and trial["checks"] == 1
        await core.process(answer("trial-2"))

    async with AutonomousCore(path, clock=clock) as core:
        # A small positive baseline lies near the decision threshold.
        active = await present(core, "new", loneliness=0.27)
        adjustment = active["calibration"]
        assert adjustment["status"] == "active" and adjustment["offset"] == cal["candidate"]
        assert active["expected"] == pytest.approx(adjustment["baseline"] + adjustment["offset"], abs=1e-8)
        assert adjustment["baseline_decision"] == "consider" and active["decision"] == "wait"
        assert adjustment["changed"]
        review = (await core.process(answer("new")))["review"]
        assert review["error"] == review["candidate_error"]
        assert abs(review["error"]) < abs(review["baseline_error"])
        assert not (await core.process(dict(type="tick", id="monitor")))["sent"]


async def test_active_offset_stays_local_and_is_removed_after_harm(tmp_path):
    async with AutonomousCore(tmp_path / "rollback.db", clock=start()) as core:
        await train(core)
        for uid in ("check-a", "check-b"):
            await present(core, uid)
            await core.process(answer(uid))
        for uid in ("box-a", "box-b"):
            await present(core, uid, subject="box")
            await core.process(answer(uid))
        other = await present(core, "box-c", subject="box")
        assert other["calibration"]["status"] == "collecting" and other["calibration"]["offset"] == 0
        await core.process(answer("box-c"))
        active = await present(core, "changed")
        assert active["calibration"]["status"] == "active"
        # A new circumstance makes the previously useful negative correction harmful.
        await control_state(core, 0.60)
        review = (await core.process(answer("changed")))["review"]
        assert abs(review["error"]) > abs(review["baseline_error"])
        next_prediction = await present(core, "next")
        cal = next_prediction["calibration"]
        assert cal["status"] == "rejected" and cal["offset"] == 0
        assert next_prediction["expected"] == cal["baseline"]
        assert next_prediction["decision"] == cal["baseline_decision"]


async def test_late_response_to_parallel_forecast_cannot_advance_two_checks(tmp_path):
    async with AutonomousCore(tmp_path / "overlap.db", clock=start()) as core:
        await train(core)
        first = await present(core, "first-open")
        second = await present(core, "second-open")
        assert first["calibration"]["checks"] == second["calibration"]["checks"] == 0
        review = (await core.process(answer("second-open")))["review"]
        assert abs(review["candidate_error"]) < abs(review["baseline_error"])
        await core.process(answer("first-open"))
        next_one = await present(core, "next")
        assert next_one["calibration"]["status"] == "testing"
        assert next_one["calibration"]["checks"] == 1 and not next_one["calibration"]["offset"]


async def test_corrupt_counterexample_cannot_leave_calibration_active(tmp_path):
    import json

    async with AutonomousCore(tmp_path / "missing-review.db", clock=start()) as core:
        await train(core)
        for uid in ("check-a", "check-b", "last"):
            await present(core, uid)
            await core.process(answer(uid))
        async with core._db.turn():
            def corrupt(db):
                row = json.loads(db.execute("SELECT result FROM autonomous_events WHERE id='last-end'").fetchone()[0])
                row["review"]["baseline_error"] = 1
                db.execute("UPDATE autonomous_events SET result=? WHERE id='last-end'", (json.dumps(row),))
            await core._db._run(corrupt)
        new = await present(core, "next")
        assert new["calibration"]["offset"] == 0 and new["calibration"]["checks"] == 0


async def test_previous_release_comparison_has_no_invented_candidate(tmp_path):
    import json

    async with AutonomousCore(tmp_path / "old.db", clock=start()) as core:
        for uid in ("one", "two"):
            await present(core, uid)
            await core.process(answer(uid))
        current = await present(core, "pending")
        async with core._db.turn():
            def downgrade(db):
                row = json.loads(db.execute("SELECT result FROM autonomous_events WHERE id='pending'").fetchone()[0])
                row["anticipation"].pop("calibration")
                row["anticipation"].pop("reference")
                row["anticipation"].pop("periods")
                row["anticipation"]["model"] = "contact.forecast.v1"
                db.execute("UPDATE autonomous_events SET result=? WHERE id='pending'", (json.dumps(row),))
            await core._db._run(downgrade)
        linked = (await core.process(answer("pending")))["review"]
        assert linked["expected"] == current["expected"] and "candidate_error" not in linked
        later = await present(core, "later")
        assert later["calibration"]["samples"] == 1 and later["calibration"]["offset"] == 0


async def test_one_outlier_cannot_become_a_rule_and_positive_bias_is_bounded(tmp_path):
    async with AutonomousCore(tmp_path / "positive.db", clock=start()) as core:
        for uid in ("one", "two"):
            await present(core, uid)
            await core.process(answer(uid))
        for index in range(3):
            uid = f"other-{index}"
            signal = await present(core, uid)
            assert signal["calibration"]["status"] == "collecting"
            await control_state(core, 0.85)
            await core.process(answer(uid))
        trial = (await present(core, "test"))["calibration"]
        assert trial["status"] == "testing" and 0 < trial["candidate"] <= 0.01
        assert trial["offset"] == 0
