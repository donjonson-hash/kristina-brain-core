"""Check time, evidence boundaries and independent relationship tracks."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from kristina_brain.affect_shadow import Episode
from kristina_brain.disclosure import Observation
from kristina_brain.relationship_choice import Choice
from kristina_brain.relationship_history import Estimate, Ratings, Sample, project

NOW = datetime(2026, 12, 21, tzinfo=UTC)
DAYS = {"trust_days": 2, "bond_days": 4, "readiness_days": 1}
EVENT = Episode("one", "latest", NOW, ())


def test_independent_half_lives_and_waiting_change_evidence_without_creating_recovery():
    old = replace(EVENT, event_id="old", at=NOW - timedelta(days=4))
    first = Sample(old, "a", Ratings(0, 0, 0), "withhold")
    last = Sample(EVENT, "a", Ratings(10, 10, 10), "defer")
    result = project([first, last], at=NOW, **DAYS)
    # Four days span two, one and four half-lives respectively.
    assert result.trust == Estimate(8, 1.25, 2)
    assert result.bond == Estimate(20 / 3, 1.5, 2)
    assert result.readiness == Estimate(160 / 17, 17 / 16, 2)
    later = project([last, first], at=NOW + timedelta(days=4), **DAYS)
    assert later.trust == replace(result.trust, weight=1.25 / 4)
    assert later.bond == replace(result.bond, weight=1.5 / 2)
    assert later.readiness == replace(result.readiness, weight=17 / 256)


def test_missing_scores_do_not_become_zero_or_follow_the_decision():
    older = replace(EVENT, event_id="old", at=NOW - timedelta(days=2))
    first = Sample(older, "a", Ratings(trust=0), "share")
    last = Sample(EVENT, "a", Ratings(bond=9), "withhold")
    local = NOW.astimezone(timezone(timedelta(hours=5, minutes=30)))
    result = project(iter([first, last, replace(first)]), at=local, **DAYS)
    assert result.events == 2
    assert result.trust == Estimate(0, 0.5, 1)
    assert result.bond == Estimate(9, 1, 1)
    assert result.readiness == Estimate(None, 0, 0)
    assert project([replace(first, decision="defer"), last], at=NOW, **DAYS) == result


def test_history_rejects_conflicting_events_mixed_relationships_and_future_evidence():
    original = Sample(EVENT, "a", Ratings(2, 8, 3), "withhold")
    other = replace(original, episode=replace(EVENT, event_id="other"))
    for invalid in (
        replace(original, decision="share"),
        replace(original, ratings=Ratings(9, 8, 3)),
        replace(other, recipient="b"),
        replace(other, episode=replace(other.episode, scope="two")),
        replace(other, episode=replace(other.episode, at=NOW + timedelta(seconds=1))),
    ):
        with pytest.raises(ValueError):
            project([original, invalid], at=NOW, **DAYS)
    with pytest.raises(ValueError):
        project([original], at=NOW.replace(tzinfo=None), **DAYS)


def test_scales_and_half_lives_reject_invalid_values_even_without_observations():
    for field in ("trust", "bond", "readiness"):
        for value in (True, -1, 11, 2.5, "3"):
            with pytest.raises(ValueError):
                Ratings(**{field: value})
    for field in DAYS:
        for value in (False, 0, -1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                project([], at=NOW, **{**DAYS, field: value})


def test_only_direct_private_decisions_cross_the_choice_boundary():
    private = Observation("one", "latest", "private", opportunity=True, choice="withhold")
    public = replace(private, topic="public", choice="share")
    choice = Choice("one", "latest", "a", True, False, None, private, public)
    scores = Ratings(8, 9, 6)
    assert Sample.from_choice(EVENT, choice, scores) == Sample(EVENT, "a", scores, "withhold")
    share = replace(choice, private=replace(private, choice="share", delivered=False))
    assert Sample.from_choice(EVENT, share, scores).decision == "share"
    assert Sample.from_choice(EVENT, replace(share, contact=False), scores).decision is None
    for row in (
        replace(private, opportunity=False, choice=None, silence_reason="wants_space"),
        replace(private, choice=None, delivered=True),
        replace(private, choice=None),
        replace(private, delivered=True),
        replace(private, error=True),
    ):
        sample = Sample.from_choice(EVENT, replace(choice, private=row), scores)
        assert sample == Sample(EVENT, "a", scores, None)
        assert sample != replace(sample, decision="defer")
    for wrong in (replace(EVENT, scope="two"), replace(EVENT, event_id="old")):
        with pytest.raises(ValueError):
            Sample.from_choice(wrong, choice, scores)


def test_long_silence_preserves_each_axis_even_when_absolute_weights_underflow():
    # Last trust evidence predates the only bond reading by 2,000 days.
    old = replace(EVENT, event_id="old", at=NOW - timedelta(days=2000))
    older = replace(old, event_id="older", at=old.at - timedelta(days=2))
    rows = [
        Sample(older, "a", Ratings(trust=2)),
        Sample(old, "a", Ratings(trust=8)),
        Sample(EVENT, "a", Ratings(bond=7)),
    ]
    result = project(rows, at=NOW + timedelta(days=5000), **DAYS)
    assert result.trust == Estimate(6, 0, 2)
    assert result.bond == Estimate(7, 0, 1)
    assert result.readiness == Estimate(None, 0, 0)
