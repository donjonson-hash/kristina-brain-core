"""Revision keeps old evidence visible as counts, never as source material."""

from kristina_brain.autonomous.panel import _return_choice


def test_revision_displays_unequal_histories_and_hides_private_sources():
    item = dict(status="idle")
    heading = "<h3>Пересмотр предпочтения</h3>"
    assert heading in _return_choice({"significance": item})
    options = [
        dict(object_id="<letter>", samples=3, positive=2, negative=1, mean=0.02, low=-0.01, high=0.08,
             text="private", source_id="private"),
        dict(object_id="book", samples=2, positive=2, negative=0, mean=0.12, low=0.12, high=0.12),
    ]
    item.update(status="attend", selected="book", reason="return_gain", return_choice=dict(
        method="leave_one_out", samples=None, baseline=0.3, turns=1, cost=0.030375, options=options,
        evidence=["private"],
    ))
    body = _return_choice({"significance": item})
    assert heading in body and "В фокусе внимания · book" in body
    assert "&lt;letter&gt;" in body and "<letter>" not in body
    assert "private" not in body and "None" not in body
    assert "Эпизодов — 3 · Повышение — 2 · Снижение — 1" in body
    assert "Эпизодов — 2 · Повышение — 2 · Снижение — 0" in body
    assert "Среднее изменение +0,02" in body and "от −0,01 до +0,08" in body
    options[0]["negative"] = 2
    body = _return_choice({"significance": item})
    assert "Данные для сравнения неполны" in body and "В фокусе" not in body
