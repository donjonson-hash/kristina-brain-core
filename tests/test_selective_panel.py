"""The display must never present a retrospective comparison as a new choice."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


async def test_selection_preserves_the_original_and_stops_showing_a_choice_on_closure(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "panel.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        await loop.step()
        state = await loop.view()
        await loop.finish()

    def section():
        return render(state).split("<h2>Выбор опыта</h2>", 1)[1].split("</section>", 1)[0]

    last = state["history"][-1]
    assert "нет данных" in section()
    last.pop("anticipation")
    assert "Выбор опыта" not in render(state)
    forecast = dict(status="predicted", decision="wait", at=last["at"], object_id="private-object",
                    event_id="private-event", samples=10, expected=0.0007, low=0.0006, high=0.0008)
    last["anticipation"] = forecast
    assert "нет данных" in section()

    item = dict(period="private-key", elapsed_seconds=60, from_minutes=0, until_minutes=2,
                samples=8, total=10, status="predicted",
                decision="consider", expected=0.0031, offset=-0.0012, closed=False, basis=["private-basis"])
    forecast["selection"] = item
    before = section()
    assert "Рассмотреть контакт" in before and "+0,0031" in before and "−0,0012" in before
    assert "от 0 до 2 мин" in before and "8 из 10" in before and "private" not in before
    assert "Верхняя граница не входит" in before
    assert "+0,0007" in render(state) and "+0,0007" not in before

    item["elapsed_seconds"] = 120
    assert "Интервал не подтверждён" in section() and "+0,0031" not in section()
    item.update(elapsed_seconds=3600, from_minutes=32, until_minutes=64, samples=0, status="insufficient")
    assert "от 32 до 64 мин" in section() and "0 из 10" in section() and "+0,0031" not in section()
    item.update(elapsed_seconds=43200, from_minutes=512, until_minutes=1024, samples=2,
                status="predicted", closed=True, expected=0.009)
    after = section()
    assert "Сверка по фактической паузе · 720 мин" in after
    assert "от 512 до 1024 мин" in after and "2 из 10" in after
    assert "+0,009" in after and "Рассмотреть контакт" not in after and "private" not in after
    assert "+0,0007" in render(state)
    item["status"] = "insufficient"
    assert "недостаточно опыта" in section() and "+0,009" not in section()
    item["status"] = "unavailable"
    assert "недоступна" in section() and "−0,0012" not in section()
