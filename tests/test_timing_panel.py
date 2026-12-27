"""Never present morning evidence as known before a prediction was checked."""
from kristina_brain.autonomous.panel import _outlook


def test_timing_panel_distinguishes_precheck_and_new_evidence():
    point = dict(v_cognitive=0.5, loneliness=0.3)
    item = dict(status="forecast", at="2026-12-25T22:00:00+00:00", target="2026-12-26T07:00:00+00:00",
                samples=8, before=point, predicted=point, actual=point, conditions={})

    def render():
        return _outlook({"outlook": item}, str)

    rule = dict(status="testing", samples=8, checks=3, feature="after_fraction", threshold=0.5,
                estimates=[0.15, 0.85])
    item.update(timing=dict(observations=8, after_sleep=3, age_minutes=10.5, state=dict(rule, feature="age_minutes",
                            threshold=6.5), choice=rule, revisit="open", source_id="private"),
                next_timing=dict(choice=dict(rule, status="active", checks=4)))
    assert "Время событий" in render() and "10,5 мин" not in render() and "85 %" not in render()
    item["status"] = "reviewed"
    body = render()
    assert "До консолидации — 5 · после — 3" in body and "10,5 мин" in body
    assert "Минут с последнего события ≤ 6,5" in body and "Доля событий после консолидации ≤ 50 %" in body
    assert body.index("без применения") < body.index("После проверки") < body.index("Правило подтверждено")
    assert "private" not in body and "остался открытым" not in body
    rule["status"] = "active"
    assert "остался открытым" in render()
    item["timing"]["after_sleep"] = 9
    assert "Время событий" not in render()
    del item["timing"]
    assert "Время событий" not in render() and "Условия ошибок" in render()
