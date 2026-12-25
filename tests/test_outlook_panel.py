"""The morning comparison belongs to the evening forecast and stays private."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


async def test_outlook_panel_tracks_only_confirmed_snapshots(tmp_path):
    clock = FixedClock(datetime(2026, 12, 27, 5, 30, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "panel.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "Asia/Colombo")
        await loop.step()
        state = await loop.view()
        await loop.finish()

    heading = "<h2>Прогноз после сна</h2>"
    state.pop("outlook", None)
    assert heading not in render(state)

    def section():
        return render(state).split(heading, 1)[1].split("</section>", 1)[0]

    item = dict(status="collecting", samples=2)
    state["outlook"] = item
    assert "минимум 3 завершённые ночи" in section()

    choice = dict(evening="wait", predicted="consider", plan=True, actual="decline", object_id="private")
    item.update(status="forecast", samples=3, at="2026-12-25T17:30:00+00:00", target="2026-12-26T01:30:00+00:00",
                before=dict(v_cognitive=0.41, loneliness=0.52), predicted=dict(v_cognitive=0.82, loneliness=0.23),
                actual=dict(v_cognitive=0.71, loneliness=0.34), choice=choice, event_id="private")
    body = section()
    assert "25.12.2026 · 23:00:00" in body and "26.12.2026 · 07:00:00" in body
    assert "намерение утром вернуться" in body and "без открытия письма" in body
    assert "Факт" not in body and "0,71" not in body and "Воздержаться" not in body

    item["status"] = "reviewed"
    body = section()
    assert "Факт" in body and "0,41</td><td>0,82</td><td>0,71" in body
    assert "0,52</td><td>0,23</td><td>0,34" in body
    assert body.index("Подождать") < body.index("Рассмотреть контакт") < body.index("Воздержаться")
    assert "private" not in render(state)

    choice.update(cancelled=True, predicted="<private>")
    assert "переоценка недоступна" in section() and "Воздержаться" not in section()
    assert "private" not in render(state)
    item.pop("choice")
    assert "Выбор" not in section() and "0,71" in section()
    item["target"] = "private"
    assert "неполны" in section() and "private" not in render(state)
    item["status"] = "skipped"
    assert "Нет подтверждённого цикла" in section() and "0,71" not in section()
