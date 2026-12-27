"""Private attention is visible without exporting its source records."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


async def test_return_projection_is_signed_private_and_compatible_with_old_ticks(tmp_path):
    clock = FixedClock(datetime(2026, 12, 26, 9, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "panel.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        await loop.step()
        state = await loop.view()
        await loop.finish()

    last = state["history"][-1]
    heading = "<h2>Возврат к опыту</h2>"
    assert heading in render(state) and "Сравнение появится" in render(state)
    last.pop("significance")
    assert heading not in render(state)

    options = [dict(object_id="<letter>", low=0.07, high=0.12, text="private"),
               dict(object_id="book", low=-0.05, high=0.03)]
    item = last["significance"] = dict(
        status="attend", reason="return_gain", selected="<letter>",
        return_choice=dict(baseline=0.4, samples=2, turns=1, cost=0.030375, options=options, evidence="private"),
    )
    panel = render(state)
    assert "private" not in panel and "<letter>" not in panel and "return_gain" not in panel
    body = panel.split(heading, 1)[1].split("</section>", 1)[0]
    assert "В фокусе внимания · &lt;letter&gt;" in body
    assert "от +0,07 до +0,12" in body and "от −0,05 до +0,03" in body
    assert "0,030375" in body and "Исходное значение — 0,4" in body
    options[1]["high"] = 0.11
    item.update(status="abstain", selected=None, reason="return_overlap")
    panel = render(state)
    assert "Пауза</b>" in panel and "диапазоны изменений пересекаются" in panel
    options[1]["low"] = float("nan")
    assert "Данные для сравнения неполны" in render(state)
