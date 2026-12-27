"""A change of mind must not turn a plan or a rejected option into an action."""
from kristina_brain.autonomous.panel import _competition


def test_competing_plans_and_execution_have_distinct_public_details():
    item = dict(status="planned", selected="<letter>", deferred=["book", "<map>"], spent=0.035, scene="hidden",
                options=[dict(subject="<letter>", kind="retry", gain=0.05, cost=0.03, source="private"),
                         dict(subject="book", kind="return"), dict(subject="<map>", kind="explore")])
    last = dict(competition=item)
    plan = _competition(last)
    assert "В плане · &lt;letter&gt;" in plan and "Отложено · book, &lt;map&gt;" in plan
    assert "Ожидаемая польза · 0,05" in plan and "Цена по дефициту · 0,03" in plan
    assert not any(token in plan for token in ("Фактический расход", "<map>", "<letter>", "hidden", "private"))
    item.update(status="revised", selected="<map>", deferred=["book", "<letter>"], reason="changed")
    revision = _competition(last)
    assert "В плане · &lt;map&gt;" in revision and "Выбрано" not in revision
    item.update(status="chosen", reason="preference")
    chosen = _competition(last)
    assert "Выбрано · &lt;map&gt;" in chosen and "Фактический расход · 0,035" in chosen
    item.update(status="abstain", reason="tie")
    tie = _competition(last)
    assert "оценки равны" in tie and "Выбрано" not in tie and "Фактический расход" not in tie
