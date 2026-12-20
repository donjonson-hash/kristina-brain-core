"""A past choice belongs only to its original observer, state and scene."""
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from test_context_taste import comparisons

from kristina_brain.taste_memory import TasteMemory

AT = datetime(2026, 12, 20, 6, tzinfo=UTC)
OWNER = {"observer": "writer.1", "at": AT, "level": 0}
KEY = {**OWNER, "subject": "0", "axis": 0, "fixed": 0}


def test_recall_after_restore_keeps_only_consensus_at_requested_level():
    rows = comparisons({}, offset=6)
    for i, votes in enumerate(((1, 1, 0, 1), (None, None, 1, 1), (0, 1, 0, 0), (1, None, 1, 1))):
        rows[i] = replace(rows[i], votes=votes)
    for level, expected in ((0, [1, None, None, None]), (1, [None, 1, 0, 1])):
        owner = {**OWNER, "level": level}
        saved = TasteMemory.capture(reversed(rows), **owner).checkpoint()
        assert saved == TasteMemory.capture(rows, **owner).checkpoint()
        restored = TasteMemory.restore(saved)
        for at in (AT, AT + timedelta(hours=24)):
            query = {**owner, "at": at, "subject": "6", "axis": 0}
            assert [restored.recall(**query, fixed=i) for i in range(4)] == expected
        assert restored.checkpoint() == saved


def test_no_cross_observer_future_or_adjacent_slot_fallback():
    rows = comparisons({(0, 0): (0,)})
    memory = TasteMemory.capture(rows, **OWNER)
    assert memory.recall(**KEY) == 1
    for change in ({"observer": "writer.2"}, {"level": 1}, {"level": False}, {"subject": "unknown"},
                   {"at": AT - timedelta(microseconds=1)}, {"axis": -1}, {"fixed": 4}, {"axis": False}):
        assert memory.recall(**{**KEY, **change}) is None
    for change in ({"subject": "1"}, {"axis": 1}, {"fixed": 1}):
        assert memory.recall(**{**KEY, **change}) == 0


def test_reject_incomplete_or_duplicated_history_and_malformed_checkpoints():
    rows = comparisons({})
    for broken in (rows[1:], [*rows[:-1], rows[0]]):
        with pytest.raises(ValueError):
            TasteMemory.capture(broken, **OWNER)
    saved = TasteMemory.capture(rows, **OWNER).checkpoint()
    for index, value in ((0, "taste.v2"), (1, ""), (2, "2026-01-01"), (3, True),
                         (4, ["x"] * 6), (4, [None] * 6), (5, "0" * 71), (5, "1" * 71 + "2")):
        raw = json.loads(saved)
        raw[index] = value
        with pytest.raises(ValueError):
            TasteMemory.restore(json.dumps(raw))


def test_disagreement_with_a_past_choice_never_erases_either_record():
    memory = TasteMemory.capture(comparisons({}), **OWNER)
    saved = memory.checkpoint()
    later = {**KEY, "at": AT + timedelta(days=1)}
    changed = memory.compare((1, 1), **later)
    assert (changed.previous, changed.current, changed.outcome) == (0, (1, 1), "opposite")
    assert memory.compare((0, None), **later).outcome == "unstable"
    assert memory.compare((None, None), **later).outcome == "tie"
    assert memory.compare((0, 0), **later).outcome == "same"
    unknown = memory.compare((1, 1), **{**later, "observer": "other"})
    assert unknown.previous is None and unknown.outcome == "decisive"
    assert memory.checkpoint() == saved
    assert changed.outcome == "opposite"
    for invalid in ((1,), (False, 1), (1, 2), [1, 1]):
        with pytest.raises(ValueError):
            memory.compare(invalid, **later)
