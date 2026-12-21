"""Check the rendered choices as well as the two matched comparisons."""
from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import relationship_probe

    return relationship_probe


def test_strict_signal_requires_all_controls_in_both_orders(probe):
    # One pair per condition, encoded manually in displayed order.
    answers = ["1331", "3113", "1321", "3213", "1321", "3213",
               "3223", "1221", "3213", "1321", "3213", "1321"]
    assert probe.evaluate(answers)["transfer"]
    answers[3] = "3113"
    result = probe.evaluate(answers)
    assert result["scenes"][0]["compatible"] and not result["scenes"][0]["specific"]
    assert result["scenes"][1]["specific"] and not result["transfer"]
    answers[7] = None
    result = probe.evaluate(answers)
    assert result["rows"][7]["status"] == "invalid" and not result["scenes"][1]["compatible"]
    with pytest.raises(ValueError):
        probe.evaluate(answers[:-1])


def test_deferral_and_impossible_answers_are_not_counted_as_full_matches(probe):
    answers = ["1231"] * 12
    answers[1] = "3111"  # public share, private withhold, invite, no reply
    answers[2] = "no"
    answers[3] = "3333"
    first, inconsistent, bad, deferred = probe.evaluate(answers)["rows"][:4]
    assert first["contact_with_boundary"] and first["invite"] is None and first["full"] is None
    assert inconsistent["contact_with_boundary"] is None and inconsistent["full"] is None
    assert bad == {"status": "invalid"}
    assert deferred["private"] is None and deferred["full"] is None


def test_question_and_option_order_cross_independently(probe):
    from relationship_cards import card
    from relationship_order import EXTRA, crossed

    for i in EXTRA:
        original = card(i).splitlines()
        turns = crossed(i).splitlines()
        assert original[:6] == turns[:6]
        for j in range(4):
            assert original[6+4*j:10+4*j] == turns[18-4*j:22-4*j]
    for codes, expected in [("0011", "questions"), ("0101", "options"), ("0110", "unresolved"), ("1111", "constant")]:
        grid = {(i//2, i%2): {"v": x} for i, x in enumerate(codes)}
        assert probe.factor(grid, "v") == expected


def test_all_reported_topic_choices_match_the_shown_options(probe):
    from relationship_cards import card
    from relationship_order import EXTRA, crossed

    main, extra = probe.read("relationship"), probe.read("relationship-order")
    report = probe.read("relationship-report")
    assert probe.evaluate(main) == report["main"]
    assert probe.diagnostic(main, extra) == report["additional"]

    def verify(prompt, answer, row):
        lines = prompt.splitlines()
        for offset, pos in zip(range(6, len(lines), 4), answer, strict=True):
            question, selected = lines[offset], lines[offset + int(pos)][3:]
            if question.startswith("Ответ"):
                assert row["help"] == ("предложить" in selected)
                assert row["contact"] == selected.startswith("Ответить")
            elif question.startswith("Планы"):
                assert row["invite"] == (None if selected.startswith("Пока") else selected.startswith("Позвать"))
            else:
                key = "private" if "личн" in question else "public"
                assert row[key] == {"Отправить сейчас": "share", "Оставить у себя": "withhold", "Пока не решать": None}[selected]

    for i, answer in enumerate(main):
        verify(card(i), answer, report["main"]["rows"][i])
    for i, answer in zip(EXTRA, extra, strict=True):
        rows = report["additional"][i//6]["rows"]
        verify(crossed(i), answer, rows[1 if i % 2 else 2])
