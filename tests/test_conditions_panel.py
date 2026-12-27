"""Display what was known at each point without leaking private evidence."""
from kristina_brain.autonomous.panel import _outlook


def test_conditions_separate_shadow_checks_from_active_rules():
    point = dict(v_cognitive=0.65, loneliness=0.28)
    item = dict(status="forecast", samples=8, at="2026-12-25T22:00:00+00:00", target="2026-12-26T07:00:00+00:00",
                before=point, predicted=point, actual=point)

    def render():
        return _outlook({"outlook": item}, str)

    assert "Условия ошибок" not in render()
    rule = dict(status="testing", samples=8, checks=3, feature="observations", threshold=7.5,
                estimates=[0.1, 0.8], event_id="private")
    item.update(conditions=dict(state=dict(status="ambiguous", samples=8, checks=0), choice=rule),
                next_conditions=dict(state=dict(status="collecting", samples=2, checks=0),
                                     choice=dict(rule, status="active", checks=4)))
    body = render()
    assert "Условия ошибок" in body and "Ожидаем данные" in body and "Нет однозначной связи" in body
    assert "Ночные события ≤ 7,5 → 10 % · выше → 80 %" in body and "подтверждено" not in body
    item.update(status="reviewed", context_check=dict(observations=12, choice=dict(estimate=0.8, pooled=0.45),
                                                     revisit="open", source_id="private"))
    body = render()
    assert body.index("без применения") < body.index("ночных событий 12") < body.index("Правило подтверждено")
    assert "С учётом условия 80 % · без него 45 %" in body and "остался открытым" not in body
    assert "private" not in body and "testing" not in body
    rule["status"] = "active"
    assert "остался открытым" in render()
    rule.update(feature=["private"], estimates=[float("nan"), False])
    item["context_check"].update(observations="<private>")
    body = render()
    assert "private" not in body and "nan" not in body and "остался открытым" not in body
