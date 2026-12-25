"""Only the current, localized consequence summary may leave the monitor."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


async def test_latest_contact_time_sign_and_privacy(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "monitor.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "Asia/Colombo")
        await loop.step()
        clock.advance(minutes=1)
        await loop.step()
        state = await loop.view()
        await loop.finish()

    prior, current = state["history"]
    current.pop("valuation", None)
    assert "Оценка последствий" not in render(state)
    measurement = dict(
        status="measured", object_id="<letter>", event_id="<event>", at="2026-12-25T08:59:21+00:00",
        contact_turns=1, before=dict(loneliness=0.32, v_cognitive=0.77),
        after=dict(loneliness=0.28, v_cognitive=0.735), relief=0.024, cost=0.017325, value=0.006675,
        text="Содержание разговора", evidence=[{"source_id": "private-id"}],
    )
    prior["valuation"] = dict(measurement, object_id="stale")
    current["valuation"] = measurement
    panel = render(state)
    assert "Оценка последствий" in panel and "25.12.2026 · 14:29:21" in panel
    assert "0,32 → 0,28" in panel and "0,77 → 0,735" in panel and "+0,006675" in panel
    assert "&lt;letter&gt;" in panel and "&lt;event&gt;" in panel
    assert all(value not in panel for value in ("<letter>", "<event>", "Содержание разговора", "private-id", "stale"))

    current["valuation"] = dict(measurement, relief=0, value=-0.017325)
    assert "Итог −0,017325" in render(state)
    current["valuation"] = {"status": "idle"}
    idle = render(state)
    assert "Измерений пока нет" in idle and "stale" not in idle and "&lt;letter&gt;" not in idle
