"""Exercise intervals and evidence gaps within one explicitly dated relationship."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from kristina_brain.affect_shadow import Episode
from kristina_brain.disclosure import Observation
from kristina_brain.relationship_choice import Choice
from kristina_brain.relationship_duration import Visit, follow_up
from kristina_brain.relationship_history import Ratings
from kristina_brain.relationship_impact import Reading

EVENT = Episode("club", "promise", datetime(2026, 1, 1, tzinfo=UTC), ())
GAP = timedelta(days=7)


def visit(day, score, private="withhold", public="share", *, key=None, scope="club", person="friend"):
    key = key or f"day{day}"
    event = Episode(scope, key, EVENT.at + timedelta(days=day), ())
    choice = Choice(scope, key, person, True, None, None,
                    Observation(scope, key, "private", opportunity=True, choice=private),
                    Observation(scope, key, "public", opportunity=True, choice=public))
    return Visit(event, choice, Reading(score, Ratings()), EVENT.event_id if day >= 0 else None)


BASE = visit(-1, 2, "share")


def track(*rows, reference=BASE):
    return follow_up(reference, EVENT, iter(rows), tolerance=1, spacing=GAP)


def test_recovery_is_bracketed_and_needs_a_second_dated_measurement():
    high, low, early, second = visit(1, 8), visit(90, 3), visit(96, 2), visit(97, 3)
    partial = track(early, high, low, replace(low))
    assert partial.observations == 3
    assert partial.burden.confirmed is None and not partial.joint_visits
    result = track(second, early, high, low)
    assert result.burden.previous_opposite == high.episode.at
    assert result.burden.first == low.episode.at
    assert result.burden.confirmed == second.episode.at
    assert result.boundary.first == high.episode.at
    assert result.joint_visits == (second.episode.at,)


def test_rebound_resets_only_burden_and_resumption_resets_only_the_boundary():
    rows = [visit(1, 7), visit(10, 2), visit(20, 2)]
    rebound = visit(21, 8)
    later = visit(30, 2)
    result = track(*rows, rebound, later)
    assert result.boundary.first == rows[0].episode.at
    assert result.burden.previous_opposite == rebound.episode.at and result.burden.confirmed is None
    assert result.joint_visits == (rows[-1].episode.at,)
    reopened = visit(50, 1, "share")
    result = track(*rows, rebound, later, visit(38, 2), reopened)
    assert result.burden.confirmed == visit(38, 2).episode.at
    assert result.boundary.changed is False and result.boundary.confirmed is None
    assert result.joint_visits == (rows[-1].episode.at, visit(38, 2).episode.at)


def test_missing_observations_on_opposite_axes_cannot_be_combined_into_one_visit():
    high, low = visit(1, 7), visit(10, 2)
    quiet = visit(17, 1, None)
    blocked = replace(quiet.choice.private, opportunity=False, silence_reason="wants_space")
    quiet = replace(quiet, choice=replace(quiet.choice, private=blocked))
    unscored = visit(18, None)
    closed = visit(19, 1, "withhold", "withhold")
    deferred = visit(21, 2, None)
    result = track(high, low, quiet, unscored, closed, deferred)
    assert result.burden.confirmed == quiet.episode.at
    assert result.boundary.last == unscored.episode.at
    assert result.burden.last == deferred.episode.at
    assert not result.joint_visits


def test_missing_or_preexisting_restriction_is_not_a_new_change():
    rows = [visit(1, 8), visit(10, 3), visit(30, 2)]
    for ref in (visit(-1, 2), visit(-1, 2, None)):
        result = track(*rows, reference=ref)
        assert result.burden.confirmed and result.boundary.changed is None
        assert not result.joint_visits
    unknown = track(*rows, reference=visit(-1, None, "share"))
    assert unknown.burden.changed is None and unknown.boundary.confirmed
    assert not unknown.joint_visits
    assert not track(visit(1, 2), *rows[1:]).joint_visits
    assert not track(visit(1, 8, "share"), *rows[1:]).joint_visits


def test_reject_mixed_series_conflicts_and_ambiguous_chronology():
    first = visit(1, 8)
    for other in (visit(2, 4, person="other"), visit(2, 4, scope="other"),
                  replace(visit(2, 4), origin="another"), visit(1, 1), visit(1, 8, key="same_time"),
                  visit(2, 2, key=EVENT.event_id), visit(2, 2, key=BASE.episode.event_id), visit(0, 8)):
        with pytest.raises(ValueError):
            track(first, other)
    with pytest.raises(ValueError):
        replace(first, choice=BASE.choice)
    with pytest.raises(ValueError):
        track(first, reference=replace(visit(2, 1, "share"), origin=None))
    for tolerance, spacing in ((-1, GAP), (11, GAP), (True, GAP), (1, timedelta(0))):
        with pytest.raises(ValueError):
            follow_up(BASE, EVENT, [], tolerance=tolerance, spacing=spacing)


def test_private_share_breaks_the_run_even_if_the_public_choice_is_unknown():
    result = track(visit(1, 8), visit(10, 2), visit(15, 2, "share", None),
                   visit(20, 2), visit(30, 2))
    assert result.boundary.first == visit(20, 2).episode.at
    assert result.boundary.previous_opposite == visit(15, 2).episode.at
    assert result.boundary.confirmed and not result.joint_visits
