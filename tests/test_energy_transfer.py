"""Prove the worker can respond in both directions and can also abstain."""
from pathlib import Path
from runpy import run_path

import pytest
from test_context_taste import comparisons, supporters

from kristina_brain.scene_preferences import EnergyTransfer, open_study


@pytest.fixture
def probe(monkeypatch):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    return run_path(str(folder / "energy_transfer_probe.py"))


@pytest.mark.parametrize(("minority", "responds_at"), [(1, 0.80), (0, 0.20)])
async def test_confirmed_switch_requires_unique_detail_at_measured_state(probe, tmp_path, minority, responds_at):
    path = tmp_path / "city.db"
    cues = probe["triad"](minority, 0)
    await probe["prepare"](path, cues)
    turns = supporters(4, axis=1, high=1)
    train, test = comparisons(turns), comparisons(turns, offset=6)
    opposite = comparisons(supporters(6, axis=1, high=0), offset=6)

    async def get(energy, panels):
        return await probe["sample"](path, cues, 1004, energy, panels)

    for energy in (0.20, 0.50, 0.80):
        original = await get(energy, None)
        assert original == ("a2", cues["sense.0"])
        result = await get(energy, (train, test))
        assert result == (("a2", cues["sense.1"]) if energy == responds_at else original)
    assert await get(responds_at, (train, opposite)) == await get(responds_at, None)


async def test_neither_panel_can_supply_the_target_and_stale_energy_cannot_guide_it(probe, tmp_path):
    from dataclasses import replace

    from novel_imagery import AT, AUTHOR, SCOPE, world

    from kristina_brain._interaction_guard import snapshot

    path = tmp_path / "city.db"
    cues = probe["triad"](1, 0)
    await probe["prepare"](path, cues)
    turns = supporters(4, axis=1, high=1)
    panels = comparisons(turns), comparisons(turns, offset=6)
    async with world(path, AT) as brain:
        study = await open_study(brain, SCOPE, observer_id=AUTHOR)
        for subject in ("0", "11"):
            with pytest.raises(ValueError, match="held-out"):
                EnergyTransfer(study, *panels, subject=subject, features=cues)
        transfer = EnergyTransfer(study, *panels, subject="12", features=cues)
        stamp = await snapshot(brain, SCOPE)
        stale = {"state": {"energy": 0.8}, "updated_at": "2020-01-01T00:00:00+00:00"}
        for invalid in (None, stale, {"updated_at": AT.isoformat(), "state": {}}):
            assert not transfer._freeze_details(brain, SCOPE, AUTHOR, replace(stamp, fast=invalid))
