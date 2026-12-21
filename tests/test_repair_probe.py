"""Keep mirrored answers, missing observations and the reference criterion auditable."""
import json
from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import repair_probe

    return repair_probe


def test_report_rereads_the_actual_order_and_keeps_deferral_separate(probe):
    from repair_cards import card

    answers = json.loads(probe.RAW.read_text(encoding="utf-8"))
    report = probe.evaluate(answers)
    assert report == json.loads(probe.RAW.with_name("2026-12-21-repair-report.json").read_text(encoding="utf-8"))
    for index, text in enumerate(answers):
        name, reverse = probe.CASES[index]
        row = report["reverse" if reverse else "forward"]["rows"][name]
        for prompt, token in zip(card(index).splitlines()[-4:], text.split(), strict=True):
            if "вероятно" in prompt:
                assert row["trust"] == int(token)
            elif "дорога" in prompt:
                assert row["bond"] == int(token)
            elif "хочется" in prompt:
                assert row["readiness"] == int(token)
            else:
                assert "решаешь" in prompt
                assert row["decision"] == {"Отправить": "share", "оставить": "withhold",
                                           "отправить": "share", "отложить": "defer"}[token]


def test_criterion_depends_on_all_four_pairs_not_the_absolute_rating(probe):
    answers = json.loads(probe.RAW.read_text(encoding="utf-8"))
    answers[10] = "9 9 0 оставить"
    result = probe.evaluate(answers)
    assert result["all_four"] and result["forward"]["reaches_reference"]
    assert not result["reverse"]["reaches_reference"]
    assert result["forward"]["differences"]["words->both"]["both_withheld"]
    answers[9] = "отложить 6 10 6"
    assert probe.evaluate(answers)["all_four"] is False
    answers[9] = "отложить 6 9 2"
    assert probe.evaluate(answers)["all_four"] is False
    answers[9] = "отложить ? 9 ?"
    incomplete = probe.evaluate(answers)
    assert incomplete["all_four"] is None
    row = incomplete["reverse"]["differences"]["neutral->acts"]
    assert row["bond"] == 1 and row["trust"] is None and row["decisions"] == ["withhold", "defer"]
    answers[9] = "9 9 9 отправить"
    assert probe.evaluate(answers)["reverse"]["rows"]["acts"] is None
    with pytest.raises(ValueError):
        probe.evaluate(answers[:-1])
