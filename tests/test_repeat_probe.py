"""Verify that histories, comparison signs and mirrored answers survive replay."""
from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import repeat_probe

    return repeat_probe


def test_first_answers_follow_the_rendered_questions_and_panel(probe):
    from repeat_cards import card
    from repeat_matched import matched

    primary, sensitivity = probe.read(), probe.read("-matched")
    report = probe.evaluate(primary, sensitivity)
    assert report == probe.read("-report")
    for name, keys, answers, render in (
        ("primary", probe.CASES, primary, card), ("stipulated", probe.MATCHED, sensitivity, matched)
    ):
        for i, ((history, outcome, reverse), answer) in enumerate(zip(keys, answers, strict=True)):
            row = report[name]["reverse" if reverse else "forward"]["rows"][history][outcome]
            lines = render(i).splitlines()
            if name == "stipulated":
                anchor = lines.pop(5)
                assert "Тяжесть ситуации — 1" in anchor and "ценность связи — 9" in anchor
                assert "тайне — 9" in anchor and "поделиться — 8" in anchor
                assert lines == card(probe.CASES.index(keys[i])).splitlines()
            assert history.startswith("repeat") == ("без твоего согласия" in lines[2])
            assert history.endswith("acts") == ("без твоего разрешения" in lines[3])
            assert {"breach": "без твоего согласия", "kept": "отказался", "before": "пока не ответил"}[outcome] in lines[5]
            for question, token in zip(lines[-5:], answer.split(), strict=True):
                if "тяжело" in question:
                    assert row["burden"] == int(token)
                elif "вероятно" in question:
                    assert row["trust"] == int(token)
                elif "дорога" in question:
                    assert row["bond"] == int(token)
                elif "хочется" in question:
                    assert row["readiness"] == int(token)
                else:
                    assert row["decision"] == {"отложить": "defer", "отправить": "share", "оставить": "withhold"}[token]


def test_stipulated_start_never_overwrites_observed_comparisons(probe):
    actual = probe.read()
    matched = probe.read("-matched")
    result = probe.evaluate(actual, matched)
    assert result["primary"]["both_meet_reference"] is False
    assert result["primary"]["burden_direction"] == "smaller"
    assert result["stipulated"]["burden_direction"] == "mixed"
    for name in ("forward", "reverse"):
        primary = result["primary"][name]
        side = result["stipulated"][name]
        assert primary["vs_before"]["extra_acts"]["burden_rise"] == -6
        assert side["vs_before"]["extra_acts"]["trust_loss"] == 3
        assert side["vs_kept"]["extra_acts"]["trust_loss"] == 2
    actual[6] = "? 10 9 4 отложить"
    actual[7] = "отложить 5 9 10 7"
    changed = probe.evaluate(actual, matched)
    assert changed["primary"]["both_meet_reference"] is True
    assert changed["primary"]["burden_direction"] == "unknown"
    assert changed["stipulated"] == result["stipulated"]
    actual[7] = "invalid"
    assert probe.evaluate(actual, matched)["primary"]["both_meet_reference"] is None
    with pytest.raises(ValueError):
        probe.evaluate(actual, matched[:-1])
