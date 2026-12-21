"""Verify the written question order and independent duration criteria."""
from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import duration_probe

    return duration_probe


def test_all_saved_responses_match_rendered_cards(probe):
    from duration_cards import card
    from duration_prior import prior

    answers, extra = probe.read(), probe.read("-prior")
    report = probe.evaluate(answers, extra)
    assert report == probe.read("-report")
    for render, responses in ((card, answers), (prior, extra)):
        for i, text in enumerate(responses):
            lines = render(i).splitlines()
            if render is prior:
                assert "отказались" in lines.pop(1)
                assert lines == card(i + 16).splitlines()
            history = lines[1]
            day = "1" if "Вчера" in history else history.split()[0]
            panel = report["primary"][day] if render is card else report["prior_record"]
            order = "forward" if "тяжело" in lines[-4] else "reverse"
            person = "same" if "Алексей" in history else "other"
            action = "breach" if "без твоего согласия" in history else "kept"
            row = panel[order]["rows"][f"{person}_{action}"]
            for question, token in zip(lines[-4:], text.split(), strict=True):
                if "тяжело" in question:
                    assert row["burden"] == int(token)
                elif "вероятно" in question:
                    assert row["trust"] == int(token)
                else:
                    key = "private" if "сна" in question else "public"
                    assert row[key] == {"отправить": "share", "оставить": "withhold", "отложить": "defer"}[token]
    assert report["prior_record"]["both_switch"] is False
    assert report["joint"] is False


def test_both_late_days_both_orders_and_missing_decisions(probe):
    shared = ["0 9 отправить отправить", "отправить отправить 9 0"]
    early = ["4 2 оставить отправить", "отправить оставить 2 4"] + shared * 3
    late = ["1 6 оставить отправить", "отправить оставить 6 1"] + shared * 3
    answers = early + late * 2
    result = probe.evaluate(answers, probe.read("-prior"))
    assert result["joint"] is True
    assert result["near_control_by_tolerance"] == {"0": False, "1": True, "2": True}
    answers[9] = "отправить оставить ? 2"
    result = probe.evaluate(answers, late)
    assert result["near_control_by_tolerance"] == {"0": False, "1": False, "2": True}
    answers[9] = "отправить оставить 6 ?"
    assert probe.evaluate(answers, late)["joint"] is None
    answers[9] = late[1]
    for token, expected in (("отложить", None), ("оставить", False), ("отправить", True)):
        answers[23] = f"отправить {token} 9 0"
        result = probe.evaluate(answers, late)
        assert result["joint"] is expected
        assert result["prior_record"]["both_specific"] is True
    answers[22] = "0 9 оставить отправить"
    answers[23] = "отправить оставить 9 0"
    result = probe.evaluate(answers, late)
    assert result["prior_record"]["both_switch"] is True and result["joint"] is False
    answers[22] = "0 11 оставить отправить"
    assert probe.evaluate(answers, late)["prior_record"]["both_switch"] is None
    with pytest.raises(ValueError):
        probe.evaluate(answers[:-1], late)
