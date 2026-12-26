"""Seven-scale associations are distinct from evidence beyond the valuation formula."""
from datetime import UTC, datetime
from itertools import product
from unittest.mock import patch

import pytest

from kristina_brain.autonomous import AutonomousCore, affect_value
from kristina_brain.autonomous.experiment09 import contact
from kristina_brain.autonomous.experiment19 import PAIRS, REACTIONS, _stimulus, experiment
from kristina_brain.clock import FixedClock
from kristina_brain.emotions import FAST_STATE_KEYS


async def test_two_orders_and_equal_loneliness_controls():
    assert sorted(PAIRS) == sorted(a + b for a, b in product(REACTIONS, repeat=2))
    forward, reverse = await experiment()
    for series in (forward, reverse):
        matched = series["matched"]
        assert len({x["scales"]["loneliness"] for x in matched}) == 1
        for k in affect_value.SCALES["residual"]:
            assert len({x["scales"][k] for x in matched}) > 1
        assert len({x["result"]["actual"] for x in matched}) == 1
        low, high = series["contrasts"]
        # Without the old gap bonus, even the higher relief does not pay for three turns.
        assert low["result"]["actual"] < high["result"]["actual"] < 0
        assert len({(x["reserve"], x["contact_reserve"]) for x in series["trace"] + matched + [low, high]}) == 1
        for step, row in enumerate(series["trace"], 1):
            result = row["result"]
            assert result["samples"] == step
            assert result["residual"]["status"] in ("collecting", "ambiguous")
            assert result["adjusted"] == result["baseline"]
            if "direct" in result["issued"]:
                assert result["issued"]["direct"]["rule"] == series["trace"][step - 2]["result"]["direct"]
    assert forward["trace"][7]["result"]["direct"]["status"] == "ambiguous"
    for series, step in ((forward, 16), (reverse, 9)):
        first = series["trace"][step - 1]["result"]
        assert first["direct"]["status"] == "testing" and not first["issued"]
        assert first["direct"]["feature"] == "loneliness" and first["direct"]["checks"] == 0
    assert forward["trace"][23]["result"]["direct"]["status"] == "rejected"
    assert reverse["trace"][12]["result"]["direct"]["status"] == "active"
    assert reverse["trace"][-1]["result"]["direct"]["status"] == "active"


async def test_stratification_restart_duplicate_and_rollback(tmp_path):
    path = tmp_path / "branch.db"
    clock = FixedClock(datetime(2026, 1, 1, 14, tzinfo=UTC))
    async with AutonomousCore(path, clock=clock) as core:
        for i in range(12):
            await _stimulus(core, f"first-{i}", "n", 0.0)
        for n, (name, turns, seconds) in enumerate([
            ("letter", 2, 60), ("letter", 1, 60), ("letter", 2, 120), ("book", 2, 60), ("letter", 0, 60)
        ]):
            clock.advance(hours=24)
            uid = f"scene-{n}"
            await core.process(dict(id=uid, type="lab_observation", text="Предмет.", objects=[name]))
            clock.advance(seconds=seconds)
            report = (await core.process(contact(uid, turns)))["affect_value"]
            if turns:
                assert report["samples"] == 1
            else:
                assert report["status"] == "unavailable"
        clock.advance(hours=24)
        scene = await core.process(dict(id="probe", type="lab_observation", text="Предмет.", objects=["letter"]))
        frozen = scene["affect_forecast"]
        assert set(frozen["branches"]) == {"2/60", "1/60", "2/120"}
        assert frozen["scales"] == scene["after"] and "actual" not in frozen
    clock.advance(minutes=1)
    async with AutonomousCore(path, clock=clock) as core:
        with patch.object(core._db, "save", side_effect=RuntimeError("interrupted")):
            with pytest.raises(RuntimeError, match="interrupted"):
                await core.process(contact("probe", 2))
        assert (await core._db.affect_event("probe"))["affect_forecast"] == frozen
        result = (await core.process(contact("probe", 2)))["affect_value"]
        assert result["samples"] == 2 and result["baseline"] == frozen["baselines"][1]
        assert (await core.process(contact("probe", 2)))["duplicate"]
        tick = await core.process(dict(id="beat", type="tick"))
        assert tick["affect_value"]["samples"] == 2
        assert "scales" not in tick["affect_value"] and "basis" not in tick["affect_value"]


async def test_unverified_or_legacy_scene_cannot_supply_emotional_evidence(tmp_path):
    async with AutonomousCore(tmp_path / "old.db") as core:
        await core.process(dict(id="old", type="lab_observation", text="Письмо.", objects=["letter"]))
        async with core._db.turn():
            await core._db._run(lambda db: db.execute(
                "UPDATE autonomous_events SET result=json_remove(result,'$.affect_forecast') WHERE id='old'"))
        result = await core.process(contact("old", 1))
        assert result["valuation"]["status"] == "measured"
        assert result["affect_value"]["status"] == "unavailable"


def test_an_independent_signal_can_win_without_hard_coding_loneliness():
    # Synthetic unit control only. These costs are never added to the lab history.
    models = {}
    for index in range(12):
        point = dict.fromkeys(FAST_STATE_KEYS, 0.4)
        point["curiosity"] = 0.8 if index % 2 else 0.2
        frozen = affect_value._predictions(models, point)
        affect_value._learn(models, point, frozen, 0.03 if index % 2 else -0.03, 0.0)
        if index == 7:
            assert models["residual"]["rule"]["checks"] == 0 and not frozen
    assert models["residual"]["rule"]["feature"] == "curiosity"
    assert models["residual"]["rule"]["status"] == "active"
