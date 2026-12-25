"""Only completed checks supply a new estimate. Identifiers never appear in the panel."""
from kristina_brain.autonomous.panel import _reliability


def test_prior_is_visible_before_a_check_but_an_update_requires_an_outcome():
    check = dict(status="planned", trust=dict(confirmed=4, absent=1, probability=5 / 7, after=5 / 8,
                                              source_id="private-source", message_id="private-letter"))
    last = dict(verification=check)
    assert "нет сообщения" in _reliability({"verification": {"status": "idle"}})
    for status in ("planned", "waiting", "declined", "cancelled", "aligned", "absent"):
        check["status"] = status
        html = _reliability(last)
        assert "Доверие к источнику" in html and "71,4 %" in html
        assert ("62,5 %" in html) == (status == "absent")
        assert "private" not in html and "не доказывает обман" in html
    check["trust"]["probability"] = float("nan")
    assert "Недостаточно данных" in _reliability(last)
