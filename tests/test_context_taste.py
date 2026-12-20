"""Only repeatable changes in the same direction can transfer to unseen subjects."""
from itertools import product
from pathlib import Path

import pytest

from kristina_brain.context_taste import Comparison, confirm, nominate, summarize


def comparisons(turns, offset=0):
    """Specify the high-energy winners of strict reversals. Other pairs stay unchanged."""
    rows = []
    for subject, axis, fixed in product(range(6), range(3), range(4)):
        winners = turns.get((subject, axis), ())
        votes = (0, 0, 0, 0)
        if fixed < len(winners):
            high = winners[fixed]
            votes = (1 - high, 1 - high, high, high)
        rows.append(Comparison(str(subject + offset), axis, fixed, votes))
    return rows


def supporters(count, axis=2, high=0):
    return {(subject, axis): (high, high) for subject in range(count)}


@pytest.mark.parametrize(("votes", "expected"), [
    ((0, 0, 1, 1), "reversed"),
    ((1, 1, 0, 0), "reversed"),
    ((1, 1, 1, 1), "same"),
    ((None, None, None, None), "both_tied"),
    ((None, None, 1, 1), "one_tied"),
    ((0, 0, None, None), "one_tied"),
    ((0, 1, 1, 1), "unstable"),
    ((0, 0, 1, None), "unstable"),
])
def test_strict_reversal_requires_two_decisive_repeats_per_level(votes, expected):
    assert Comparison("arch", 0, 0, votes).outcome == expected


def test_support_is_per_subject_and_one_counterexample_disqualifies_it():
    turns = supporters(3) | {(3, 2): (0,), (4, 2): (0, 0, 0, 1)}
    panel = summarize(comparisons(turns))
    assert panel.counts[4][2] == (3, 1)
    assert panel.support[2] == (3, 0)
    assert nominate(panel) is None
    turns[3, 2] = (0, 0)
    assert nominate(summarize(comparisons(turns))) == (2, 0)


def test_holdout_cannot_break_a_training_tie_or_replace_the_selected_rule():
    training = summarize(comparisons(supporters(4)))
    competitor = supporters(6, axis=1, high=1)
    tied = summarize(comparisons(supporters(6) | competitor))
    assert nominate(tied) is None
    for count, expected in [(3, None), (4, (2, 0))]:
        holdout = summarize(comparisons(supporters(count) | competitor, offset=6))
        assert nominate(holdout) == (1, 1)
        assert confirm(tied, holdout) is None
        assert confirm(training, holdout) == expected
    opposite = summarize(comparisons(supporters(6, high=1), offset=6))
    assert confirm(training, opposite) is None


def test_incomplete_duplicate_and_partially_reused_subjects_are_rejected():
    rows = comparisons(supporters(6))
    with pytest.raises(ValueError):
        summarize(rows[:-1])
    with pytest.raises(ValueError):
        summarize([*rows[:-1], rows[0]])
    with pytest.raises(ValueError):
        confirm(summarize(rows), summarize(comparisons(supporters(6), offset=5)))


def test_mirrored_cards_preserve_feature_values_and_ties(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "examples"))
    from context_cards import TRAIN, layout
    from context_taste_probe import decode

    # A single tie moves from the first card to the last. All other choices
    # change physical sides on repetition and change features between levels.
    low = ("011111" + " 111111" * 11, "222222 " * 11 + "222220")
    high = ("222222 " * 12, "111111 " * 12)
    decoded = decode(TRAIN, (low, high))
    by_card = {(r.subject, r.axis, r.fixed): r.votes for r in decoded}
    for index, (subject, axis, fixed, left) in enumerate(layout(TRAIN, 0)):
        initial = left if index else None
        assert by_card[str(subject), axis, fixed] == (initial, initial, 1 - left, 1 - left)

    always_first = ("111111 " * 12,) * 2
    biased = decode(TRAIN, (always_first, high))
    assert all(row.outcome == "unstable" for row in biased)
    assert nominate(summarize(biased)) is None
    with pytest.raises(ValueError):
        decode(TRAIN, (low, (high[0], high[1].replace("1", "3", 1))))
