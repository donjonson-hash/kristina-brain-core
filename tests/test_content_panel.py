"""Only an evaluated outcome may expose the observed change and its forecast error."""
from kristina_brain.autonomous.panel import _content


def test_content_reports_signed_changes_without_revealing_content_or_pending_outcomes():
    item = dict(status="pending", subject="<book>", expected=0.1, actual=-0.02, error=-0.12,
                reaction="frustration", before=0.101, after=0.05, samples=1, text="hidden", source="private")
    last = {"content": item}
    pending = _content(last)
    assert "Последствия выбора" in pending and "&lt;book&gt;" in pending and "+0,1" in pending
    assert not any(word in pending for word in ("Разочарование", "−0,02", "−0,12", "0,05", "Наблюдений"))
    item["status"] = "evaluated"
    result = _content(last)
    assert "Разочарование" in result and "Наблюдений · 1" in result
    assert "Ошибка (факт минус прогноз)</span><b>−0,12" in result
    assert "Изменение оценки пользы</span><b>−0,051" in result
    assert all(word not in result + pending for word in ("<book>", "hidden", "private"))
    item.update(after=0.15, error=0.04, actual=0.14, reaction="curiosity")
    positive = _content(last)
    assert "+0,049" in positive and "+0,04" in positive and "Любопытство" in positive
    item["status"] = "cancelled"
    assert "Любопытство" not in _content(last)
