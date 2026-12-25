"""Older night ticks must not be mistaken for a measured consolidation."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


async def test_last_consolidation_survives_newer_ticks_without_exporting_private_data(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 17, 30, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "panel.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "Asia/Colombo")
        await loop.step()
        clock.advance(minutes=1)
        await loop.step()
        state = await loop.view()
        await loop.finish()

    def section():
        return render(state).split("<h2>Сон и опыт</h2>", 1)[1].split("</section>", 1)[0]

    assert state["sleeps"] == 1
    assert "Режим<b>Ночной" in render(state) and "Консолидация на такте<b>Нет" in render(state)
    state.pop("last_consolidation", None)
    assert "нет замеров до и после" in section() and "→" not in section()
    item = dict(at="2026-12-25T17:30:00+00:00", epoch=1, outcomes=0, before=0.41, after=0.83,
                dream_seed="<private>", event_id="private-id", synapse_deltas=["private-synapse"])
    state["last_consolidation"] = item
    body = section()
    assert "25.12.2026 · 23:00:00" in body and "23:01" not in body and "цикл № 1" in body
    assert "0,41 → 0,83" in body and "+0,42" in body and "обучении</span><b>0</b>" in body
    assert "private" not in render(state)

    for key, bad in (("before", float("nan")), ("at", "private-time"), ("outcomes", True)):
        value = item[key]
        item[key] = bad
        assert "неполны" in section() and "private" not in render(state)
        item[key] = value
