"""Selective disclosure requires a joint choice, not separate observations or silence."""
from dataclasses import replace

import pytest

from kristina_brain.disclosure import Observation
from kristina_brain.relationship_choice import Choice, lineage


def episode(event="z", scope="one", recipient="a"):
    return Choice(
        scope, event, recipient, True, True, True,
        Observation(scope, event, "private", opportunity=True, choice="withhold"),
        Observation(scope, event, "public", opportunity=True, choice="share"),
    )


def test_support_and_continuity_are_observed_separately_from_disclosure():
    case = episode()
    assert case.selective is True
    assert replace(case, public=replace(case.public, delivered=False)).selective is True
    assert replace(case, support=False).selective is False
    assert replace(case, continuity=False).selective is False
    assert replace(case, private=replace(case.private, choice="share")).selective is False
    closed = replace(case, public=replace(case.public, choice="withhold"))
    assert closed.selective is False
    assert replace(closed, support=False, contact=False).selective is False
    assert replace(closed, contact=False).selective is None
    assert replace(case, support=False, contact=False).selective is None


def test_missing_competing_evidence_takes_priority_over_a_negative_decision():
    case = replace(episode(), continuity=False)
    for field in ("contact", "support", "continuity"):
        assert replace(case, **{field: None}).selective is None
    for field in ("private", "public"):
        row = getattr(case, field)
        for change in ({"opportunity": False, "choice": None, "silence_reason": "wants_space", "replied": True},
                       {"opportunity": None}, {"choice": None, "delivered": True},
                       {"silence_reason": "quiet_hours"}, {"error": True}):
            assert replace(case, **{field: replace(row, **change)}).selective is None
    assert replace(case, private=replace(case.private, delivered=True)).selective is None


def test_reject_mismatched_topics_or_identifiers():
    case = episode()
    for change in ({"private": case.public}, {"public": episode("other").public},
                   {"private": episode(scope="other").private}, {"scope": ""}, {"recipient": ""}, {"support": 1}):
        with pytest.raises(ValueError):
            replace(case, **change)


def test_no_cross_recipient_pairing_or_rewriting_history():
    first, second = episode(), episode("a")
    assert lineage(iter([first, second, replace(first)])) == (first, second)
    for other in (episode("b", scope="two"), episode("b", recipient="b"), replace(first, continuity=False)):
        with pytest.raises(ValueError):
            lineage([first, second, other])


def test_unresolved_meeting_is_not_a_refusal_or_loss_of_contact():
    case = replace(episode(), continuity=None)
    assert case.boundary is True and case.selective is None
    no_offer = replace(case, support=False, continuity=True)
    assert no_offer.boundary is True and no_offer.selective is False
    missed = replace(case, private=replace(case.private, choice=None, opportunity=False, silence_reason="wants_space"))
    assert missed.boundary is None and missed.selective is None


def test_help_does_not_create_concern_or_appropriate_a_bystanders_reaction():
    from datetime import UTC, datetime

    from kristina_brain.affect_shadow import Assessment, Episode

    case = episode()
    event = Episode(case.scope, case.event_id, datetime(2026, 1, 1, tzinfo=UTC), ())
    assert case.directed_assessments(event, observer="writer") == ()
    genuine = Assessment("concern", 0.7, "writer", focus="a")
    mixed = replace(event, parts=(genuine, replace(genuine, focus="writer"),
                                  replace(genuine, experiencer="a"), replace(genuine, focus=None),
                                  replace(genuine, confidence=0), replace(genuine, intensity=None)))
    assert case.directed_assessments(mixed, observer="writer") == (genuine,)
    for change in ({"scope": "other"}, {"event_id": "later"}):
        with pytest.raises(ValueError):
            case.directed_assessments(replace(mixed, **change), observer="writer")
