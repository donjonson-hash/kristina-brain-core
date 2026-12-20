"""The background worker receives only a scoped, unambiguous out-of-subject contrast."""
from pathlib import Path
from runpy import run_path

import pytest
from test_aesthetics import panel

from kristina_brain.image_affect import Feeling
from kristina_brain.interaction import Settings
from kristina_brain.scene_preferences import VisualTransfer, open_study


@pytest.fixture
async def visual_city(tmp_path, monkeypatch):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    probe = run_path(str(folder / "visual_transfer_probe.py"))
    path = tmp_path / "city.db"
    cues = probe["triad"](1, 0)
    await probe["prepare"](path, 6, cues)
    return path, probe, cues


async def test_worker_changes_only_for_one_supported_match(visual_city):
    path, probe, cues = visual_city

    async def trial(rows):
        return await probe["sample"](path, 6, cues, 1004, rows)

    ordinary = await trial(None)
    assert ordinary == ("a2", (1, 0, 0))
    assert await trial(panel(lambda s, v, b: 3*b[2])) == ("a2", (0, 0, 1))
    assert await trial(panel(lambda s, v, b: 3*b[1])) == ("a2", (0, 1, 0))
    # Two alternatives share the preferred value. The original draw must stand.
    assert await trial(panel(lambda s, v, b: 3*(1-b[0]))) == ordinary
    assert await trial(panel(lambda s, v, b: 2)) == ordinary


async def test_previously_scored_subject_and_local_responses_cannot_leak_into_transfer(visual_city):
    path, probe, cues = visual_city
    training = panel(lambda s, v, b: 4*b[1])
    async with probe["world"](path, probe["AT"]) as brain:
        scope, author = probe["SCOPE"], probe["AUTHOR"]
        study = await open_study(brain, scope, observer_id=author)
        with pytest.raises(ValueError):
            VisualTransfer(study, training, subject="5", features=cues)
        with pytest.raises(ValueError):
            VisualTransfer(study, training, subject="6", features={**cues, "unknown": (0, 0, 0)})
        transfer = VisualTransfer(study, training, subject="6", features=cues)

        async def judge(image):
            return Feeling.parse("j2")

        await study.assess(0, study.images[0], judge)
        with pytest.raises(ValueError):
            await brain.interaction(scope, observer_id=author, settings=Settings(detail_study=transfer, timed_revisit=True))
        with pytest.raises(ValueError):
            VisualTransfer(study, training, subject="6", features=cues)
