"""Subject-level contrasts, wording agreement and unseen subject isolation."""
from dataclasses import replace
from itertools import product
from random import Random

import pytest

from kristina_brain.aesthetics import Rating, infer, validate


def panel(score, subjects=range(6)):
    return [
        Rating(str(subject), bits, version, score(subject, version, bits))
        for subject in subjects for version in (0, 1) for bits in product((0, 1), repeat=3)
    ]


def test_direction_follows_reactions_under_permutation_and_inversion():
    rows = panel(lambda s, v, b: 1 + 2 * b[2])
    pattern = infer(rows)
    assert (pattern.selected.axis, pattern.selected.value) == (2, 1)
    Random(72).shuffle(rows)
    assert infer(rows) == pattern
    inverted = infer(replace(row, score=4-row.score) for row in rows)
    assert (inverted.selected.axis, inverted.selected.value) == (2, 0)


def test_equal_leaders_abstain_and_a_stronger_pair_margin_breaks_a_subject_tie():
    # Both properties win in every subject, and neither is privileged by its label.
    tied = panel(lambda s, v, b: b[0] + b[1])
    assert infer(tied).selected is None
    # The second property now matters in only half the contexts in each subject.
    result = infer(panel(lambda s, v, b: b[0] + b[1] * b[2]))
    assert (result.selected.axis, result.selected.value) == (0, 1)


def test_strong_first_wording_cannot_override_dissent_or_half_support_in_the_second():
    opposed = panel(lambda s, v, b: 4 * (b[1] ^ v))
    assert infer(opposed).selected is None
    # Three subjects are neutral in version 1. Dropping them or pooling both
    # versions would allow a clear but unsupported majority.
    half = panel(lambda s, v, b: 4 * b[1] if v == 0 or s < 3 else 2)
    assert infer(half).selected is None


def test_incomplete_or_duplicated_panels_do_not_count_as_extra_evidence():
    rows = panel(lambda s, v, b: b[1])
    for broken in (rows[:-1], rows[:-1] + [rows[0]], rows[:-16]):
        with pytest.raises(ValueError):
            infer(broken)
    for invalid in (-1, 5, True, 1.5):
        with pytest.raises(ValueError):
            replace(rows[0], score=invalid)


def test_a_single_reused_subject_or_missing_version_invalidates_validation():
    training = infer(panel(lambda s, v, b: b[0]))
    with pytest.raises(ValueError):
        validate(training, panel(lambda s, v, b: b[2], range(5, 9)))
    fresh = panel(lambda s, v, b: b[0], range(6, 10))
    with pytest.raises(ValueError):
        validate(training, fresh[:-8])
    result = validate(training, fresh)
    assert result.support == (4, 4)


def test_held_out_winner_cannot_replace_or_create_a_training_decision():
    training = infer(panel(lambda s, v, b: b[0]))
    undecided = infer(panel(lambda s, v, b: 2))
    # A different axis wins every pair. The original axis now ties in all contexts.
    held_out = panel(lambda s, v, b: 4 * b[2], range(6, 10))
    result = validate(training, held_out)
    assert (result.axis, result.value, result.support) == (0, 1, (0, 0))
    assert training.selected.support == (6, 6)
    assert validate(undecided, held_out) is None
