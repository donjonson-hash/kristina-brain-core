"""A remembered find must not be rendered as a new sighting."""
from kristina_brain.autonomous.panel import _inspection


def test_earlier_find_is_distinct_from_current_miss_and_unknown_preference():
    history = [
        dict(place="<drawer>", found=False, source_id="private"),
        dict(place="<shelf>", found=True, seen=["hidden"]),
    ]
    spatial = dict(original="<drawer>", preferred="<shelf>", reason="observed", history=history)
    item = dict(status="miss", subject="letter", spatial=spatial, visits=[dict(place="<shelf>", seen=[])])
    html = _inspection({"inspection": item})
    past, current = html.split("Осмотры в текущем поиске")
    assert "Исходная подсказка · &lt;drawer&gt;" in past
    assert past.index("&lt;drawer&gt; · цель не нашли") < past.index("&lt;shelf&gt; · цель нашли")
    assert "&lt;shelf&gt; (по прошлой находке)" in past
    assert "пусто" in current and "цель нашли" not in current
    assert not any(value in html for value in ("<drawer>", "<shelf>", "hidden", "private"))
    spatial.update(preferred=None, reason="unconfirmed", history=[history[0]])
    html = _inspection({"inspection": dict(status="stopped", spatial=spatial)})
    assert "не дают оснований" in html and "shelf" not in html and "None" not in html
