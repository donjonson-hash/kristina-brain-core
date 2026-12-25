"""A conflicting report must stay separate from a confirmed relocation."""
from kristina_brain.autonomous.panel import _semantic


def test_only_evaluated_claims_show_history_and_preserve_uncertain_locations():
    facts = [
        dict(subject="book", place="shelf", status="new", previous=None, current="shelf", source="private"),
        dict(subject="book", place="shelf", status="confirmed", previous="shelf", current="shelf"),
        dict(subject="book", place="drawer", status="changed", previous="shelf", current="drawer"),
        dict(subject="book", place="table", status="conflict", previous="drawer", current="drawer"),
        dict(subject="<letter>", place="<secret>", status="conflict", previous="table", current=None),
    ]
    item = dict(status="pending", facts=facts, text="hidden")
    last = dict(content=item, inspection={"visits": [{"place": "elsewhere"}]})
    assert "Книга" not in _semantic(last)
    item.update(status="evaluated")
    html = _semantic(last)
    assert "Семантическая память" in html
    assert html.index("Новое сведение") < html.index("Повтор известного факта") < html.index("полка → ящик")
    assert "Неподтверждённое расхождение" in html and "В тексте · стол. В памяти · ящик." in html
    assert "ящик → стол" not in html
    assert "&lt;letter&gt;" in html and "&lt;secret&gt;" in html and "не установлено" in html
    assert not any(word in html for word in ("private", "hidden", "elsewhere", "<secret>", "<letter>"))
