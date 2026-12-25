"""Feature choice must precede independent evidence and survive only successful checks."""
from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.discovery import fit
from kristina_brain.autonomous.experiment09 import contact
from kristina_brain.autonomous.experiment12 import present
from kristina_brain.autonomous.experiment13 import compare, prepare
from kristina_brain.clock import FixedClock

START = datetime(2026, 12, 26, 9, tzinfo=UTC)


def test_constant_error_or_indistinguishable_features_cannot_select_a_cause():
    rows = [dict(id=str(i), elapsed=60 * i, loneliness=i / 10, night=0, v_cognitive=0.6,
                 error=-0.01 if i < 4 else 0.01) for i in range(8)]
    assert fit(rows)["status"] == "ambiguous"
    assert fit([dict(row, error=0.003) for row in rows])["status"] == "ambiguous"
    assert fit([dict(row, elapsed=60) for row in rows])["feature"] == "loneliness"


@pytest.mark.parametrize(("case", "feature"), [("pause", "elapsed"), ("rest", "loneliness")])
async def test_identical_hypothesis_accepts_only_out_of_sample_improvement(tmp_path, case, feature):
    positive, inverse, scheduled = await compare(tmp_path / "lab.db", START, case)
    assert positive["initial"] == inverse["initial"] == scheduled["initial"]
    assert positive["initial"]["feature"] == feature
    assert positive["initial"]["status"] == "testing"
    assert positive["initial"]["checks"] == 0
    assert positive["steps"][0]["discovery"] == inverse["steps"][0]["discovery"]
    for row in (positive, inverse, scheduled):
        for step in row["steps"][:4]:
            assert "expected" not in step["discovery"]
            assert step["decision"] == step["selection"]["decision"]
    assert positive["steps"][4]["discovery"]["status"] == "active"
    for other in (inverse, scheduled):
        states = [s["discovery"]["status"] for s in other["steps"]]
        assert "rejected" in states and "active" not in states
    if case == "pause":
        assert any(s["decision"] != s["selection"]["decision"] for s in positive["steps"][4:])


async def test_active_rule_is_withdrawn_after_a_harmful_measured_result(tmp_path):
    path = tmp_path / "withdraw.db"
    at, _ = await prepare(path, START, "pause")
    clock = FixedClock(at)
    async with AutonomousCore(path, clock=clock) as core:
        for i, kind in enumerate("ABBA", 11):
            uid = f"exp13-{i}"
            if i > 11:
                clock.advance(minutes=269)
                await present(core, uid)
            clock.advance(minutes=35 if kind == "A" else 60)
            result = contact(uid, 1 if kind == "A" else 3)
            await core.process(result)
            assert (await core.process(result))["duplicate"]
    async with AutonomousCore(path, clock=clock) as core:
        clock.advance(minutes=269)
        forecast = await present(core, "changed")
        rule = forecast["periods"]["m32"]["discovery"]
        assert rule["status"] == "active" and rule["counts"] == [2, 2]
        clock.advance(minutes=35)
        reply = await core.process(contact("changed", 3))
        assert reply["review"]["discovery_score"]["gain"] < -0.0005
        tick = await core.process(dict(id="closed", type="tick"))
        assert tick["anticipation"]["discovery"]["closed"]
        assert "current_decision" not in tick["anticipation"]
        after = await present(core, "after")
        assert after["periods"]["m32"]["discovery"]["status"] == "rejected"


@pytest.mark.parametrize("legacy", [False, True])
async def test_missing_rule_never_recreates_a_shadow_check(tmp_path, legacy):
    path = tmp_path / "old.db"
    at, _ = await prepare(path, START, "pause")
    clock = FixedClock(at)
    async with AutonomousCore(path, clock=clock) as core:
        async with core._db.turn():
            await core._db._run(lambda db: db.execute(
                "UPDATE autonomous_events SET result=json_remove(result,'$.anticipation.periods.m32.discovery')"
                " WHERE id='exp13-11'"
            ))
            if legacy:
                await core._db._run(lambda db: db.execute(
                    "UPDATE autonomous_events SET result=json_set(result,'$.anticipation.model','contact.forecast.v2')"
                    " WHERE id='exp13-11'"
                ))
        clock.advance(minutes=35)
        review = (await core.process(contact("exp13-11", 1)))["review"]
        assert review["status"] == ("compared" if legacy else "unavailable")
        assert "discovery_score" not in review
