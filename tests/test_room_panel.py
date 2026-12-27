"""The virtual monitor must not reveal the contents of unopened places."""
from kristina_brain.autonomous.panel import _inspection


def test_virtual_inspection_separates_plans_visits_and_focus():
    assert _inspection({}) == ""
    item = dict(status="idle", contents={"shelf": ["hidden"]}, source_id="private")
    last = {"inspection": item}
    assert "Проверка предположения" in _inspection(last)
    item.update(status="planned", subject="<letter>", next_place="<drawer>", focus="hidden", spent=0)
    plan = _inspection(last)
    assert "Цель · &lt;letter&gt;" in plan and "Следующий осмотр · &lt;drawer&gt;" in plan
    assert "hidden" not in plan and "private" not in plan and "пусто" not in plan
    visits = [dict(place="<drawer>", seen=[], source_id="private")]
    item.update(status="miss", visits=visits, next_place="shelf", spent=0.04)
    miss = _inspection(last)
    assert "пусто" in miss and "Следующий осмотр · shelf" in miss
    assert "hidden" not in miss and "private" not in miss
    visits.append(dict(place="shelf", seen=["<map>", "key"]))
    item.update(status="redirected", focus="<map>", spent=0.08)
    redirected = _inspection(last)
    assert "Новый фокус · &lt;map&gt;" in redirected and "&lt;map&gt;, key" in redirected
    assert "Следующий осмотр" not in redirected and "<map>" not in redirected
    assert "Расход за все осмотры · 0,08" in redirected and "без затрат на поиск в памяти" in redirected
    item.update(status="found", visits=[dict(place="drawer", seen=["<letter>"])], spent=0.04)
    found = _inspection(last)
    assert "обнаружен в виртуальной комнате" in found and "<letter>" not in found
    assert "map" not in found and "shelf" not in found
    item.update(status="miss", visits=[dict(place="drawer")])
    assert "пусто" not in _inspection(last)
