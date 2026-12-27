"""A remembered place is only a clue. Repeated snapshots show cumulative spending."""
from kristina_brain.autonomous.panel import _object_search


def test_recalled_place_is_private_and_is_not_a_sighting_or_another_charge():
    assert _object_search({}) == ""
    item = dict(status="idle", text="secret", source_id="secret")
    last = {"object_search": item}
    assert "Поиск отсутствующего предмета" in _object_search(last)
    item.update(status="planned", reason="preference", subject="<letter>", place="<drawer>",
                gain=0.09, cost=0.04, spent=0, changed=True)
    plan = _object_search(last)
    assert "Поиск запланирован" in plan and "&lt;letter&gt;" in plan
    assert "drawer" not in plan and "secret" not in plan and "<letter>" not in plan
    assert "+0,09" in plan and "0,04" in plan and "Расход за весь поиск 0" in plan
    item.update(status="searched", reason="remembered_place", spent=0.05, changed=False)
    result = _object_search(last)
    assert "&lt;drawer&gt;" in result and "не подтверждено" in result
    assert "<drawer>" not in result and "secret" not in result
    assert "Расход за весь поиск 0,05" in result and "Без изменений на этом такте" in result
    item.update(reason="no_trace")
    assert "drawer" not in _object_search(last)
    item.update(status="cancelled", reason="scene_changed", spent=float("nan"))
    assert "сцена изменилась" in _object_search(last) and "nan" not in _object_search(last)
    item.update(status="abstain", reason="too_costly", spent=0)
    assert "воздержаться" in _object_search(last) and "drawer" not in _object_search(last)
    item.update(reason="secret")
    assert "secret" not in _object_search(last)
