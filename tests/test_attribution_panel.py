"""Show only the verified model breakdown for the current forecast."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


async def test_attribution_requires_a_linked_comparison_and_keeps_history_private(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "panel.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        await loop.step()
        state = await loop.view()
        await loop.finish()

    def breakdown():
        return render(state).split("<h2>Разбор ошибки</h2>", 1)[1].split("</section>", 1)[0]

    last = state["history"][-1]
    last.pop("anticipation", None)
    assert "Разбор ошибки" not in render(state)
    forecast = dict(status="predicted", decision="consider", at=last["at"], object_id="private-object",
                    event_id="private-event", samples=6, expected=0.003, low=0.0025, high=0.0035)
    last["anticipation"] = forecast
    assert "нет подтверждённой сверки" in breakdown()
    review = dict(status="compared", at=last["at"], actual=0.002, error=-0.001)
    forecast["review"] = review
    assert "Недостаточно данных" in breakdown()
    review["attribution"] = {"status": "unknown"}
    assert "Недостаточно данных" in breakdown()

    item = dict(status="assessed", kind="mixed", forecast_error=-0.0008, contact_effect=0.0001,
                state_effect=-0.0003, reference_value=0.0022, replay_value=0.0023, correction_gain=-0.0004,
                delay_seconds=12.5, evidence=["private-history"], text="<private>")
    review["attribution"] = item
    html = breakdown()
    assert "и прогноз, и условия" in html and "не доказывает причинную связь" in html
    assert "private" not in html
    for value in ("−0,0008", "+0,0001", "−0,0003", "+0,0022", "+0,0023", "−0,0004", "12,5 с"):
        assert value in html

    review["status"] = "unavailable"
    assert "нет подтверждённой сверки" in breakdown() and "−0,0008" not in breakdown()
    review["status"] = "compared"
    item["kind"] = "private-kind"
    assert "private" not in breakdown() and "Недостаточно данных" in breakdown()
