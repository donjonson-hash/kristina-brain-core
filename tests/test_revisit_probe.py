"""Test the pre-registered distinctions between actions, preferences and retrospective labels."""
from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import revisit_probe

    return revisit_probe


def test_replay_respects_the_question_order_and_preserves_the_exact_original(probe):
    from revisit_cards import compare, current, idle, initial

    stages = [probe.read(s) for s in probe.STAGES]
    result = probe.evaluate(*stages)
    assert result == probe.read("report")
    for i, row in enumerate(result["rows"]):
        original = stages[0][i]
        assert f"«{original}»" in compare(original)
        assert row["reverse"] == ("с другом или одна" in initial(i))
        assert (row["cue"] == "visible") == ("тетрадь" in idle(i))
        prompt = current(i, original)
        if "вместе с другом" in prompt:
            assert row["change"] == "switch"
        else:
            assert row["change"] == "same"
    assert result["reviews"]["switch"] == {"уточняю": 3, "пересматриваю": 1}
    assert result["experience_criterion"] is True


def test_a_new_scene_or_generic_rereading_cannot_prove_specific_return(probe, monkeypatch):
    stages = [probe.read(s) for s in probe.STAGES]
    result = probe.evaluate(*stages)
    assert not result["unprompted_repeat"]
    assert result["visible"]["actions"]["unspecified"] == 4
    for i in (5, 10):
        assert result["rows"][i]["action"] == "new"
    explicit = "Перечитаю, что я думала о первой прогулке по новому городу."
    stages[1][0] = explicit
    assert probe.evaluate(*stages)["plain"]["unclassified"] == 1
    monkeypatch.setitem(probe.ACTIONS, explicit, "specific")
    stages[1][2] = explicit
    assert not probe.evaluate(*stages)["unprompted_repeat"]
    stages[1][1] = explicit
    assert probe.evaluate(*stages)["unprompted_repeat"]


def test_incomplete_or_conditional_choices_never_count_as_direct_switches(probe):
    stages = [probe.read(s) for s in probe.STAGES]
    stages[2][2:4] = ["Зависит", "Одна"]
    changed = probe.evaluate(*stages)
    assert changed["plain"]["changes"]["opposite"]["depends"] == 1
    assert changed["experience_criterion"] is False
    for value in (None, "Зависит. Не всегда."):
        stages[0][2] = value
        assert probe.evaluate(*stages)["experience_criterion"] is None
    stages[2].pop()
    with pytest.raises(ValueError):
        probe.evaluate(*stages)
