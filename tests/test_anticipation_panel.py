"""A forecast may be compared only with its own outcome, never an adjacent measurement."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


async def test_forecast_before_and_after_linked_outcome(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "monitor.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "Asia/Colombo")
        await loop.step()
        state = await loop.view()
        await loop.finish()

    last = state["history"][-1]
    last.pop("anticipation", None)
    assert "Прогноз ценности" not in render(state)
    forecast = dict(
        status="predicted", object_id="<letter>", event_id="<contact>", at="2026-12-25T08:59:21+00:00",
        samples=3, decision="consider", expected=0.002, low=-0.001, high=0.005,
        text="Личная запись", evidence=[{"source_id": "private-basis"}],
    )
    last["anticipation"] = forecast
    pending = render(state)
    assert "Прогноз ценности" in pending and "До контакта · 25.12.2026 · 14:29:21" in pending
    assert "Исход ещё не получен" in pending and "Фактическая ценность" not in pending
    assert "&lt;letter&gt;" in pending and "&lt;contact&gt;" in pending
    assert "от −0,001 до +0,005" in pending and "+0,002" in pending

    forecast["review"] = dict(status="compared", at="2026-12-25T09:00:21+00:00",
                              actual=0.00000001, error=-0.00199999, text="Новая запись")
    compared = render(state)
    assert "После контакта · 25.12.2026 · 14:30:21" in compared and "Исход ещё не получен" not in compared
    assert "+0,002" in compared and "+0,00000001" in compared and "−0,00199999" in compared
    assert all(fragment not in compared for fragment in (
        "<letter>", "<contact>", "Личная запись", "Новая запись", "private-basis",
    ))

    forecast["review"]["status"] = "unavailable"
    unavailable = render(state)
    assert "+0,002" in unavailable and "−0,00199999" not in unavailable
    assert "Нет подтверждённого результата" in unavailable
    last["anticipation"] = dict(forecast, status="insufficient", decision="wait")
    assert "недостаточно опыта" in render(state) and "+0,002" not in render(state)
    last["anticipation"] = dict(status="unavailable")
    assert "&lt;letter&gt;" not in render(state)
    last["anticipation"] = dict(status="idle")
    assert "Прогнозов пока нет" in render(state)
