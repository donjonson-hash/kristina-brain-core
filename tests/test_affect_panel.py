"""Only verified aggregate values from the last tick belong on the panel."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


async def test_affect_value_separates_direct_value_from_additional_gain(tmp_path):
    clock = FixedClock(datetime(2026, 12, 26, 9, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "panel.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        await loop.step()
        state = await loop.view()
        await loop.finish()

    tick = state["history"][-1]
    tick.pop("affect_value", None)
    heading = "<h2>Эмоции и ценность контакта</h2>"
    assert heading not in render(state)

    def section():
        return render(state).split(heading, 1)[1].split("</section>", 1)[0]

    direct = dict(status="active", feature="loneliness", samples=8, checks=5, threshold=0.31,
                  estimates=[-0.125, 0.019], source_id="private")
    residual = dict(status="testing", feature="curiosity", samples=8, checks=3, threshold=0.7,
                    estimates=[0.002, -0.001], text="private")
    item = dict(status="idle", turns=2, samples=13, actual=-0.017, baseline=0.003, direct=direct,
                residual=residual, object_id="private")
    tick["affect_value"] = item
    assert "нужны измеренные контакты" in section() and "0,017" not in section()
    item["status"] = "reviewed"
    body = section()
    assert "Базовый прогноз <b>+0,003" in body and "измеренная ценность <b>−0,017" in body
    assert "Одиночество ≤ 0,31 → −0,125 · выше → +0,019" in body
    assert "Любопытство ≤ 0,7 → +0,002 · выше → −0,001" in body
    assert body.index("подтверждено") < body.index("Поправка") < body.index("без применения")
    assert "private" not in body and "curiosity" not in body
    direct["feature"] = "<private>"
    residual["feature"] = "loneliness"
    assert "private" not in section() and "Одиночество ≤" not in section()
    item["actual"] = float("nan")
    assert "недоступны" in section() and "+0,003" not in section()
