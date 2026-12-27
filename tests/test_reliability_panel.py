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


def test_recent_and_effective_scores_respect_the_observation_boundary():
    trust = dict(confirmed=4, absent=1, probability=5 / 7, recent=0.484375, effective=0.59933036,
                 after=0.75, after_recent=0.7421875, after_effective=0.74609375, history=["private"])
    check = dict(status="declined", trust=trust)
    last = dict(verification=check)
    html = _reliability(last)
    assert html.index("71,4 %") < html.index("недавних проверок") < html.index("48,4 %")
    assert html.index("48,4 %") < html.index("Итоговая оценка доверия") < html.index("59,9 %")
    assert "После осмотра" not in html and "private" not in html
    check["status"] = "confirmed"
    html = _reliability(last)
    assert html.index("71,4 %") < html.index("75 %") < html.index("48,4 %") < html.index("74,2 %")
    assert html.index("74,2 %") < html.index("59,9 %") < html.index("74,6 %")
    trust.update(recent=True, effective="<private>", after_recent=1.2, after_effective=-0.3)
    html = _reliability(last)
    assert "71,4 %" in html and "75 %" in html and "private" not in html
    assert "недавних проверок" not in html and "Итоговая оценка доверия" not in html
