"""A shadow correction must remain distinct from a decision and a later observation."""
from datetime import UTC, datetime

from kristina_brain.autonomous import AutonomousCore
from kristina_brain.autonomous.live import Scheduler
from kristina_brain.autonomous.panel import render
from kristina_brain.clock import FixedClock


async def test_correction_status_linked_errors_and_privacy(tmp_path):
    clock = FixedClock(datetime(2026, 12, 25, 9, tzinfo=UTC))
    async with AutonomousCore(tmp_path / "panel.db", clock=clock) as core:
        loop = Scheduler(core)
        await loop.begin(60, "UTC")
        await loop.step()
        state = await loop.view()
        await loop.finish()

    last = state["history"][-1]
    last.pop("anticipation", None)
    assert "Пересмотр прогноза" not in render(state)
    forecast = dict(status="predicted", decision="consider", at=last["at"], object_id="item", event_id="probe",
                    samples=6, expected=0.003, low=0.0025, high=0.0035)
    last["anticipation"] = forecast
    assert "Нет данных для пересмотра" in render(state)
    calibration = dict(status="testing", samples=3, checks=1, baseline=0.003, baseline_decision="consider",
                       candidate=-0.002, offset=0, changed=False, evidence=["private-history"], text="<private>")
    forecast["calibration"] = calibration
    shadow = render(state)
    assert "пока не влияет на решение" in shadow and "Рассмотреть контакт · без изменения" in shadow
    assert "Пробная поправка</span><b>−0,002" in shadow and "Применённая поправка</span><b>0<" in shadow
    assert "Ошибки после контакта" not in shadow and "private" not in shadow

    calibration.update(status="active", checks=2, offset=-0.002, changed=True)
    forecast.update(expected=0.001, low=0.0005, high=0.0015, decision="wait")
    forecast["review"] = dict(status="compared", at=last["at"], actual=0.00101, baseline_error=-0.00199,
                              candidate_error=0.00001, error=0.00001, evidence=["private-contact"])
    live = render(state)
    assert "Рассмотреть контакт → Подождать" in live and "Применённая поправка</span><b>−0,002" in live
    assert "−0,00199" in live and "Пробный прогноз <b>+0,00001" in live and "private" not in live

    forecast["review"]["status"] = "unavailable"
    assert "Ошибки после контакта" not in render(state) and "−0,00199" not in render(state)
