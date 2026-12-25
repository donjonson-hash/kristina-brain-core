"""A retry plan must not disclose a layout, earlier observations or the result before a visit."""
from kristina_brain.autonomous.panel import _retry


def test_retry_shows_only_its_own_confirmed_visits_and_cost():
    retry = dict(status="planned", subject="<letter>", next_place="<drawer>", age_minutes=30,
                 spent=0, contents={"shelf": ["hidden"]}, source_id="private")
    last = dict(retry=retry, inspection=dict(visits=[dict(place="previous", seen=["old"])]))
    plan = _retry(last)
    assert "Возвращение к поиску" in plan and "Следующий осмотр · &lt;drawer&gt;" in plan
    assert "&lt;letter&gt;" in plan and "30 мин" in plan
    assert not any(word in plan for word in ("previous", "private", "hidden", "пусто", "<letter>", "<drawer>"))
    retry.update(status="miss", next_place="shelf", visits=[dict(place="<drawer>", seen=[])], spent=0.035)
    miss = _retry(last)
    assert "пусто" in miss and "Следующий осмотр · shelf" in miss
    retry["visits"].append(dict(place="shelf", seen=["<letter>"], source_id="private"))
    retry.update(status="found", spent=0.07, next_place="hidden")
    found = _retry(last)
    assert "Расход на повторные осмотры · 0,07" in found and "<span>&lt;letter&gt;</span>" in found
    assert not any(word in found for word in ("private", "hidden", "Следующий осмотр", "<letter>"))
    retry.update(status="released", visits=[dict(place="drawer")])
    assert "пусто" not in _retry(last)
