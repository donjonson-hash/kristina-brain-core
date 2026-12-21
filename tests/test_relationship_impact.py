"""Check signed changes, independent baselines and valid longitudinal pairs."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from kristina_brain.affect_shadow import Episode
from kristina_brain.relationship_history import Ratings, Sample
from kristina_brain.relationship_impact import Impact, Reading, contrast, direction, observed_change


def test_equal_final_burden_and_lower_final_trust_need_not_mean_a_larger_change():
    first = contrast(Reading(1, Ratings(9, 9, 8)), Reading(9, Ratings(4, 9, 1)))
    repeated = contrast(Reading(7, Ratings(6, 9, 4)), Reading(9, Ratings(1, 8, 1)))
    assert first == Impact(8, 5, 0, 7)
    assert repeated == Impact(2, 5, 1, 3)
    assert repeated.relative_to(first) == Impact(-6, 0, 1, -4)


def test_reversing_the_outcome_preserves_signed_changes_at_scale_limits():
    safe = Reading(0, Ratings(10, 0, 10))
    hurt = Reading(10, Ratings(0, 10, 0))
    assert contrast(hurt, safe) == Impact(-10, -10, 10, -10)
    assert contrast(safe, hurt).relative_to(contrast(hurt, safe)) == Impact(20, 20, -20, 20)
    for invalid in (-1, 11, True, 3.5, "4"):
        with pytest.raises(ValueError):
            Reading(invalid, safe.ratings)


def test_decisions_do_not_supply_missing_scores_or_erase_known_zero():
    event = Episode("club", "a", datetime(2026, 12, 21, tzinfo=UTC), ())
    later = replace(event, event_id="b", at=event.at + timedelta(hours=2))
    a = Sample(event, "writer", Ratings(0, None, 5), "share")
    b = Sample(later, "writer", Ratings(0, 7, 1), "withhold")
    change = observed_change(a, b, burden_before=None, burden_after=9)
    assert change == Impact(None, 0, None, 4)
    assert change.relative_to(Impact(2, 3, 1, None)) == Impact(None, -3, None, None)


def test_observations_require_the_same_relationship_and_distinct_ordered_events():
    start = datetime(2026, 12, 21, tzinfo=UTC)
    local = start.astimezone(timezone(timedelta(hours=5, minutes=30)))
    a = Sample(Episode("club", "a", start, ()), "writer", Ratings())
    b = Sample(Episode("club", "b", local + timedelta(seconds=1), ()), "writer", Ratings())
    assert observed_change(a, b, burden_before=1, burden_after=8).burden_rise == 7
    for invalid in (
        replace(b, recipient="editor"),
        replace(b, episode=replace(b.episode, scope="another")),
        replace(b, episode=replace(b.episode, event_id="a")),
        replace(b, episode=replace(b.episode, at=local)),
        replace(b, episode=replace(b.episode, at=local - timedelta(seconds=1))),
    ):
        with pytest.raises(ValueError):
            observed_change(a, invalid, burden_before=1, burden_after=8)


def test_order_agreement_is_strict_even_when_one_order_has_a_large_difference():
    for a, b, expected in (
        (1, 2, "larger"), (-2, -1, "smaller"), (0, 0, "equal"),
        (-1, 9, "mixed"), (0, 9, "mixed"), (-9, 0, "mixed"), (None, 0, "unknown"),
    ):
        assert direction(a, b) == direction(b, a) == expected
