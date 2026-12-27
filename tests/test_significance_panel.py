"""The panel must separate exploration from learned attention and keep episode content private."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


async def test_significance_distinguishes_novelty_and_omits_private_evidence(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "panel.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        await loop.step()
        state = await loop.view()
        await loop.finish()

    last = state["history"][-1]
    last.pop("significance", None)
    assert "Личная значимость" not in render(state)
    last["significance"] = dict(
        status="attend", reason="experience", event_id="<probe>", selected="<letter>", changed=True,
        candidates=[dict(object_id="<letter>", score=0.3, positive=2, negative=1, neutral=0,
                         evidence=[{"text": "Содержимое письма"}])],
    )
    panel = render(state)
    assert "Личная значимость" in panel and "выбор опирается на прошлый опыт" in panel
    assert "Содержимое письма" not in panel and "<letter>" not in panel and "<probe>" not in panel
    assert "&lt;letter&gt;" in panel and "&lt;probe&gt;" in panel

    last["significance"] = dict(status="explore", reason="novelty", selected="new", changed=True)
    panel = render(state)
    assert "общая любознательность" in panel and "выбор опирается на прошлый опыт" not in panel
    assert "&lt;letter&gt;" not in panel
