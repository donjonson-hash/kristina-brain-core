"""The panel separates recorded changes, frozen forecasts and later outcomes."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock
from kristina_brain.emotions import FAST_STATE_KEYS


async def test_signed_changes_do_not_disclose_the_contact_or_predict_retroactively(tmp_path):
    clock = FixedClock(datetime(2026, 12, 26, 9, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "panel.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        await loop.step()
        state = await loop.view()
        await loop.finish()

    last = state["history"][-1]
    heading = "<h2>Многомерный опыт</h2>"
    last.pop("experience", None)
    assert heading not in render(state)

    def section():
        return render(state).split(heading, 1)[1].split("</section>", 1)[0]

    item = last["experience"] = dict(status="idle", object_id="private")
    assert "Пока нет измеренного контакта" in section()
    immediate = dict.fromkeys(FAST_STATE_KEYS, 0.0)
    immediate["loneliness"] = -0.04
    item.update(status="pending", samples=11, immediate=immediate, delta=dict(immediate, curiosity=0.16),
                prediction=dict(side=1, estimate=0.9, pooled=0.5, source="private"),
                rule=dict(feature="loneliness", threshold=-0.06, status="testing", checks=3,
                          samples=8, estimates=[0.1, 0.9], text="private"), same=None)
    body = section()
    assert "Одиночество</th><td>−0,04</td><td>−0,04" in body
    assert "Любопытство</th><td>0</td><td>+0,16" in body
    assert "Δ Одиночество ≤ −0,06 → 10 % · выше → 90 %" in body
    assert "Ожидаем следующий" in body and "Прогноз совпадения <b>90 %" in body
    assert "private" not in body
    item.update(status="checked", same=False, prediction=None)
    assert "Объект оказался другим" in section() and "прогноза пока нет" in section()
    item["delta"]["anxiety"] = float("nan")
    assert "неполны" in section() and "90 %" not in section()
