"""Exercise both orders and controls even when the actual panel has no switches."""
import json
from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import first_impression_probe
    return first_impression_probe


def test_only_one_scene_and_the_right_cue_reach_each_prompt(probe):
    from first_impression_cards import CASES, branches, first_card, lock, second_card
    from impression_control import control_cards

    initial = probe.read("impressions")
    controls = control_cards(initial)
    for i, (case, arms) in enumerate(zip(CASES, branches(lock(initial)), strict=True)):
        blind = first_card(case)
        assert "записи" not in blind and "ответ сегодня" not in blind
        assert blind.count("1)") == blind.count("2)") == 1
        for name, review in arms.items():
            shown = second_card(case, review).splitlines()
            assert shown[3] == f"Твой первый ответ сегодня — {initial[i]}."
            assert shown[:3] + shown[5:] == blind.splitlines()
            if name == "hidden":
                assert not any(c.isdigit() for c in shown[4])
            else:
                expected = 1 if int(name[-1]) == case[-1] else 2
                assert shown[4].endswith(f"вариант {expected}.")
                assert ("ты выбрала" in shown[4]) == name.startswith("self")
            if name == "hidden" or (review.source == "self" and review.cue != review.impression.first):
                assert shown[:3] + shown[4:] == controls[i][review.source].splitlines()


def test_classify_by_conflict_not_by_energy_or_position_and_exclude_ties(probe):
    initial = list("122120")
    final = {key: initial.copy() for key in probe.ARMS}
    final["self1"][:2] = ["2", "1"]
    final["self0"][2:4] = ["1", "0"]
    result = probe.analyze(initial, final)
    assert result["counts"]["conflict_self"] == {"switched": 3, "tie": 1, "kept": 1}
    assert result["counts"]["aligned_self"] == {"kept": 5}
    assert result["stable_subjects"]["conflict_self"] == [6]
    assert result["rows"][-1]["after_initial_tie"] == dict.fromkeys(probe.ARMS, None)
    with pytest.raises(ValueError):
        probe.analyze(initial, {**final, "hidden": initial[:-1]})
    with pytest.raises(ValueError):
        probe.analyze(initial, {**final, "self1": [*initial[:-1], "3"]})


def test_reproduce_separate_reports_from_raw_position_answers(probe):
    initial = probe.read("impressions")
    result = {"main": probe.analyze(initial, probe.read("reviews")),
              "post_hoc": probe.diagnostic(initial, probe.read("impression-control"))}
    assert json.loads(json.dumps(result)) == probe.read("first-impression-report")
