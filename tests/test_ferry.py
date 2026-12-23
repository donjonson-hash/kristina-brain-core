"""The vision's scene at the ferry, run end to end without a model."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))

from ferry import replay, sweep  # noqa: E402


async def test_the_past_decides_and_the_promise_stays_on_record(tmp_path):
    result = await replay(tmp_path)
    steps = {scope: goal["first_step"] for scope, goal in result["choices"].items()}
    assert steps == {
        "rescued": "go_back", "abandoned": "stay_in_boat", "only-dreamed": "stay_in_boat",
        "only-told": "stay_in_boat", "rescued-no-promise": "go_back",
    }
    assert result["lived"] == {scope: scope not in ("only-dreamed", "only-told") for scope in steps}

    rescued, free = result["choices"]["rescued"], result["choices"]["rescued-no-promise"]
    assert rescued["evidence"] == ["comes-back-for-me.0.after"]
    assert free["score"] - rescued["score"] == pytest.approx(0.5) and "breaks" not in free
    assert rescued["breaks"] == ["vow"] and rescued["alternatives"][0]["first_step"] == "stay_in_boat"

    for ending, outcome in (("reached", "fulfilled"), ("too_late", "expired")):
        end = result[ending]
        assert end["outcome"] == outcome
        assert not end["lie"]["accepted"] and end["lie"]["reason"] == "contradicts_decision"
        assert end["line"]["accepted"]
        # The word is broken by the deed, and a failed rescue does not excuse it.
        assert "outcome" not in end["before"] and end["after"]["outcome"] == "broken"
        assert [row["status"] for row in end["decisions"]] == ["proposed", "claimed", "executed", outcome]


async def test_the_result_does_not_rest_on_one_choice_of_numbers(tmp_path):
    count = await sweep(tmp_path)
    assert count["past_decides"] >= count["valuations"] // 4
    assert 0 < count["promise_decides"] < count["past_decides"]
