"""A hypothesis can inform the panel only while the verified encounter is open."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


async def test_discovery_keeps_trial_and_closed_choices_private(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "panel.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        await loop.step()
        state = await loop.view()
        await loop.finish()

    def section():
        return render(state).split("<h2>Значимые обстоятельства</h2>", 1)[1].split("</section>", 1)[0]

    last = state["history"][-1]
    assert "нет данных" in section()
    last.pop("anticipation")
    assert "Значимые обстоятельства" not in render(state)
    item = dict(status="testing", feature="elapsed", threshold=91.5, samples=8, checks=3,
                closed=False, decision="consider", expected=0.0089,
                evidence=["private-sample"], text="<private>")
    forecast = dict(status="predicted", decision="wait", at=last["at"], object_id="private-object",
                    event_id="private-event", samples=11, expected=0.001, low=0.001, high=0.001, discovery=item)
    last["anticipation"] = forecast
    trial = section()
    assert "91,5 с" in trial and "пока не влияет" in trial
    assert "Рассмотреть контакт" not in trial and "+0,0089" not in trial
    assert "private" not in trial and "elapsed" not in trial

    item.update(status="active", feature="v_cognitive", threshold=0.574)
    assert "Рассмотреть контакт" not in section()
    item["checks"] = 4
    active = section()
    assert "Когнитивный ресурс при предъявлении" in active and "0,574" in active
    assert "Рассмотреть контакт" in active and "+0,0089" in active
    assert "private" not in active and "v_cognitive" not in active

    item["closed"] = True
    assert "Рассмотреть контакт" not in section() and "+0,0089" not in section()
    item["closed"] = False
    forecast["review"] = dict(status="unavailable")
    assert "Рассмотреть контакт" not in section()
    forecast.pop("review")
    item["feature"] = "<private>"
    assert "private" not in section() and "Рассмотреть контакт" not in section()
