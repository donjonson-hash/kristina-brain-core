from dataclasses import replace
from pathlib import Path

import pytest

from kristina_brain.emotions import FAST_STATE_KEYS


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    import affect_replay
    return affect_replay


def test_only_the_training_prefix_can_set_the_gain(replay):
    from affect_samples import Sample

    before = dict.fromkeys(FAST_STATE_KEYS, 0.5)
    first = Sample("concern", 0.7, before, dict(before, anxiety=0.56), 0.25, True)
    rows = [first, replace(first, intensity=0.8)]
    assert "additive" not in replay.probe(rows)
    near = replay.probe([*rows, first])
    far = replay.probe([*rows, replace(first, after=dict(before, anxiety=0.8))])
    for model in ("additive", "bounded"):
        assert near[model]["gain"] == far[model]["gain"]
        assert near[model]["last_abs_error"] < far[model]["last_abs_error"]
    assert not near["automatic_updates"]


def test_channel_is_not_a_direct_message_and_rechecks_are_not_refusals(replay):
    day = "2026-01-02T08:00:00+05:30"
    events = [[day, "sent"], [day, "channel"], [day, "sent"],
              ["2026-01-02T19:00:00Z", "wants_space"], ["2026-01-02T19:30:00Z", "wants_space"]]
    result = replay.opportunities({"status": "matched_lines", "events": events})
    assert result["checks_per_window"] == [1, 2] and result["observed_choices"] == 0
    assert result["status"] == {"censored": 1, "delivered_only": 1}


def test_changing_choice_order_does_not_create_a_specific_refusal(replay):
    predicted = ["2", "3"] + ["1", "4"] * 5
    assert replay.choices(predicted)["specific_to_personal"]
    predicted[4] = "4"
    result = replay.choices(predicted)
    assert result["pairs"][2] == ["wait", "share"]
    assert not result["recipient_signal"] and not result["specific_to_personal"]
