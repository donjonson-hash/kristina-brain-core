"""Prospective evaluation, independent outcomes, temporal ordering and withdrawal."""
from copy import deepcopy
from datetime import UTC, datetime

import pytest

from kristina_brain.autonomous import AutonomousCore, conditions
from kristina_brain.autonomous.experiment17 import experiment
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.clock import FixedClock


async def test_training_precedes_checks_and_a_new_timing_exposes_a_bad_split():
    study, = await experiment()
    trace = [t["result"] for t in study["trace"]]
    assert len(trace) == 13
    for kind in ("choice", "state"):
        fitted = trace[7]["next_conditions"][kind]
        assert fitted["status"] == "testing" and fitted["checks"] == 0
        assert fitted["feature"] == "observations"
        for i, wake in enumerate(trace[8:]):
            assert wake["conditions"][kind]["status"] == "testing"
            assert wake["conditions"][kind]["checks"] == i
            assert wake["conditions"][kind]["estimates"] == fitted["estimates"]
            assert "revisit" not in wake["context_check"]
        active = study["forecast"]["conditions"][kind]
        assert active["status"] == "active" and active["counts"] == [3, 2]
        assert min(active["gains"]) > 0
    assert "context_check" not in study["forecast"]
    trials = [t["result"] for t in study["trials"]]
    for wake in trials:
        assert not wake["choice"]["plan"] and "revisit" not in wake
        assert "revisit" not in wake["context_check"]
        for field in ("at", "predicted", "conditions", "trust"):
            assert wake[field] == study["forecast"][field]
    quiet, busy = trials[0], trials[18]
    assert quiet["context_check"]["choice"]["estimate"] < 0.5 <= busy["context_check"]["choice"]["estimate"]
    assert quiet["choice"]["actual"] == "wait" and busy["choice"]["actual"] == "decline"
    early, late = trials[-1], trials[8]
    assert early["context_check"] == late["context_check"]
    assert early["choice"]["actual"] != late["choice"]["actual"]
    assert early["next_conditions"]["choice"]["status"] == "active"
    assert late["next_conditions"]["choice"]["status"] == "rejected"


def test_no_winner_with_correlated_features_and_no_fixed_preference_for_event_count():
    rows = [dict(v_cognitive=i / 10, loneliness=0.3, observations=i, loss=float(i >= 4)) for i in range(8)]
    assert conditions._fit(rows)["status"] == "ambiguous"
    for row in rows:
        row["observations"] = 0
    assert conditions._fit(rows)["feature"] == "v_cognitive"
    for row in rows:
        row["loss"] = 0.0
    assert conditions._fit(rows)["status"] == "ambiguous"


@pytest.mark.parametrize("sides", [[0] * 8, [0, 1, 1, 0]])
def test_one_sided_evidence_or_reversed_association_cannot_activate(sides):
    rows = [dict(v_cognitive=0.5, loneliness=0.3, observations=i, loss=float(i >= 4)) for i in range(8)]
    rule = conditions._fit(rows)
    model = {}
    for side in sides:
        frozen = deepcopy(rule)
        check = dict(side=side, estimate=rule["estimates"][side], pooled=rule["pooled"])
        conditions._advance(model, rule, {}, check, 1.0 - side if 1 in sides else 0.0)
        assert rule == frozen
        rule = model["rule"]
    assert rule["status"] == "rejected"


async def test_same_instant_events_duplicate_cancelled_choice_and_upgrade(tmp_path):
    clock = FixedClock(datetime(2026, 1, 1, 22, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "events.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(3600, "UTC")
        for _ in range(3):
            await loop.step()
            clock.advance(hours=1)
            await loop.step()
            clock.advance(hours=8)
            await loop.step()
            clock.advance(hours=15)
        event = dict(id="before", type="lab_observation", text="Сигнал.", reaction="neutral", intensity=0.0)
        await core.process(event)
        await loop.step()
        old = await core._db.outlook()
        del old["pending"]["cursor"]
        event["id"] = "after"
        await core.process(event)
        assert (await core.process(event))["duplicate"]
        clock.advance(hours=1)
        await loop.step()
        clock.advance(hours=8)
        assert await conditions.before_wake(core._db, old, clock.now_utc()) is None
        wake = (await loop.step())["outlook"]
        assert wake["context_check"] == {"observations": 1}
        assert wake["next_conditions"]["state"]["samples"] == 1
        assert "choice" not in wake["next_conditions"]
        assert "Сигнал" not in str(await core._db.outlook())


def test_cancelled_choice_cannot_supply_evidence_for_either_direction():
    record = {}
    view = dict(conditions=dict(state=conditions._fit([]), choice=conditions._fit([])),
                before=dict(v_cognitive=0.3, loneliness=0.6), error=dict(v_cognitive=0.2, loneliness=0.1),
                choice=dict(evening="decline", predicted="consider", cancelled=True))
    conditions.review(record, view, dict(observations=5))
    assert view["next_conditions"]["state"]["samples"] == 1
    assert view["next_conditions"]["choice"]["samples"] == 0
    assert set(record["models"]) == {"state"}
