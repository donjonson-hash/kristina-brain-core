"""Only expose prior evidence until the morning review has been committed."""
from kristina_brain.autonomous.panel import _outlook


def test_open_revisit_keeps_evening_evidence_separate_from_morning_update():
    item = dict(status="forecast", samples=6, at="2026-12-25T22:00:00+00:00", target="2026-12-26T07:00:00+00:00",
                before=dict(loneliness=0.13, v_cognitive=0.32), predicted=dict(loneliness=0.28, v_cognitive=1.0),
                actual=dict(loneliness=0.26, v_cognitive=0.91),
                choice=dict(evening="decline", predicted="consider", plan=True, actual="consider"))
    state = {"outlook": item}
    assert "Доверие к прогнозу" not in _outlook(state, str)
    item.update(revisit="open", trust=dict(state=dict(samples=3, wins=1, losses=2, ties=0),
                choice=dict(samples=2, hits=0, misses=2, level="cautious", subject="private")),
                next_trust=dict(state=dict(samples=4, wins=2, losses=2, ties=0),
                                choice=dict(samples=3, hits=1, misses=2, level="mixed")))
    body = _outlook(state, str)
    assert "без ожидания конкретного выбора" in body and "Низкое доверие" in body
    assert "совпадений 0 из 2" in body and "После проверки" not in body and "1 из 3" not in body
    assert "private" not in body and "cautious" not in body
    item["status"] = "reviewed"
    body = _outlook(state, str)
    assert body.index("совпадений 0 из 2") < body.index("После проверки") < body.index("совпадений 1 из 3")
    assert "Точнее — 1" in body and "Точнее — 2" in body
    item["trust"]["choice"]["level"] = ["<private>"]
    item["trust"]["state"]["wins"] = 99
    body = _outlook(state, str)
    assert "private" not in body and "99" not in body and "совпадений 1 из 3" in body
