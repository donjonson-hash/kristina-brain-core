"""Separate plan changes, unprompted comparisons and interest in their causes."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from kristina_brain.preference_change import Comparison, DatedPosition, Markers, Position, compare_notes
from kristina_brain.private_revisit import NoteKey

SOLO = Position(frozenset({"solo"}))
TOGETHER = Position(frozenset({"together"}))
NOTICED = Markers(compares=True, asks_why=False, explains=False, prompted=False)


def test_a_changed_plan_and_a_ready_explanation_do_not_imply_inquiry():
    silent = Comparison(SOLO, TOGETHER, replace(NOTICED, compares=False))
    assert silent.change == "switch" and silent.unprompted_comparison is False
    assert silent.unprompted_inquiry is False
    explained = replace(silent, markers=replace(NOTICED, explains=True))
    assert explained.unprompted_comparison is True and explained.unprompted_inquiry is False
    for explains in (True, False, None):
        curious = replace(silent, markers=replace(NOTICED, asks_why=True, explains=explains))
        assert curious.unprompted_inquiry is True
        assert replace(curious, after=SOLO).unprompted_inquiry is False
        assert replace(curious, markers=replace(curious.markers, compares=False)).unprompted_inquiry is False


def test_prompt_and_missing_annotations_preserve_the_observed_switch():
    question = Comparison(TOGETHER, SOLO, replace(NOTICED, asks_why=True))
    prompted = replace(question, markers=replace(question.markers, prompted=True))
    assert prompted.change == "switch" and prompted.markers.asks_why
    assert prompted.unprompted_comparison is False and prompted.unprompted_inquiry is False
    for field in ("compares", "prompted", "asks_why"):
        partial = replace(question, markers=replace(question.markers, **{field: None}))
        assert partial.change == "switch" and partial.unprompted_inquiry is None
        assert partial.unprompted_comparison is (True if field == "asks_why" else None)


def test_ambiguous_or_missing_plans_are_not_direct_transitions():
    mixed = Position(frozenset({"solo", "together"}))
    for before, after, expected in (
        (SOLO, mixed, "mixed"), (mixed, TOGETHER, "mixed"), (mixed, mixed, "mixed"),
        (Position(None), SOLO, "unknown"), (TOGETHER, Position(None), "unknown"),
    ):
        row = Comparison(before, after, replace(NOTICED, asks_why=True))
        assert row.change == expected
        assert row.unprompted_comparison is None and row.unprompted_inquiry is None
    with pytest.raises(ValueError):
        Position(frozenset())
    with pytest.raises(ValueError):
        replace(NOTICED, compares=1)


def test_notes_need_distinct_sources_in_one_personal_history_and_absolute_time_order():
    source = NoteKey("tenant", "story", "writer", "first")
    start = datetime(2026, 9, 21, tzinfo=UTC)
    local = start.astimezone(timezone(timedelta(hours=5, minutes=30)))
    old = DatedPosition(source, "walk", start, SOLO)
    new = DatedPosition(replace(source, source="second"), "walk", local + timedelta(minutes=1), TOGETHER)
    assert new.at.tzinfo is UTC
    assert compare_notes(old, new, NOTICED) == Comparison(SOLO, TOGETHER, NOTICED)
    for field in ("tenant", "scope", "owner"):
        with pytest.raises(ValueError):
            compare_notes(old, replace(new, source=replace(new.source, **{field: "another"})), NOTICED)
    for invalid in (replace(new, source=source), replace(new, topic="writing"),
                    replace(new, at=local), replace(new, at=local - timedelta(minutes=1))):
        with pytest.raises(ValueError):
            compare_notes(old, invalid, NOTICED)
    with pytest.raises(ValueError):
        replace(new, at=local.replace(tzinfo=None))
