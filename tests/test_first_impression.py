"""A later cue can be accepted, ignored or met with a tie without rewriting either choice."""
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta

import pytest
from test_context_taste import comparisons

from kristina_brain.first_impression import FirstImpression
from kristina_brain.taste_memory import TasteMemory

NOW = datetime(2026, 12, 20, 12, tzinfo=UTC)
ITEM = FirstImpression("writer", NOW, "0", 1, 0, 0)


def history(level=1):
    rows = comparisons({(0, 1): (1,)})
    rows[5] = replace(rows[5], votes=(0, 0, 1, None))
    return TasteMemory.capture(rows, observer="writer", at=NOW - timedelta(days=1), level=level)


def test_blind_response_and_hidden_review_do_not_read_history(monkeypatch):
    memory = history()

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected memory lookup")

    monkeypatch.setattr(TasteMemory, "recall", forbidden)
    initial = replace(ITEM, first=None)
    hidden = initial.branch("hidden")
    assert hidden.cue is None and hidden.finish(1).review.impression.first is None
    for extra in ({"memory": memory}, {"level": 1}, {"memory": memory, "level": 1}):
        with pytest.raises(ValueError):
            initial.branch("hidden", **extra)


def test_conflicting_branches_share_only_the_frozen_first_response():
    memory = history()
    saved = memory.checkpoint()
    marked = ITEM.branch("mark", memory=memory, level=1)
    own = ITEM.branch("self", memory=memory, level=1)
    aligned = ITEM.branch("self", memory=history(level=0), level=0)
    assert own.impression is marked.impression is aligned.impression is ITEM
    assert own.cue == marked.cue == 1 and aligned.cue == 0
    kept, switched, tied = own.finish(0), marked.finish(1), own.finish(None)
    assert (kept.final, switched.final, tied.final) == (0, 1, None)
    assert kept.review.impression.first == switched.review.impression.first == 0
    for obj, name in ((ITEM, "first"), (marked, "cue"), (kept, "final")):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, name, None)
    assert memory.checkpoint() == saved


def test_no_fallback_to_another_observer_time_level_or_nearby_choice():
    memory = history()
    for change in ({"observer": "other"}, {"at": memory.at}, {"at": memory.at - timedelta(seconds=1)},
                   {"subject": "missing"}, {"fixed": 1}):
        with pytest.raises(ValueError):
            replace(ITEM, **change).branch("self", memory=memory, level=1)
    for level in (None, 0, True, 2):
        with pytest.raises(ValueError):
            ITEM.branch("mark", memory=memory, level=level)
    with pytest.raises(ValueError):
        ITEM.branch("self", level=1)
    with pytest.raises(ValueError):
        ITEM.branch("other", memory=memory, level=1)


def test_canonical_choices_and_aware_time_are_required():
    for change in ({"at": NOW.replace(tzinfo=None)}, {"subject": ""}, {"observer": " "},
                   {"fixed": 4}, {"axis": -1}, {"axis": True}):
        with pytest.raises(ValueError):
            replace(ITEM, **change)
    for bad in (2, -1, True, 1.0, "0"):
        with pytest.raises(ValueError):
            replace(ITEM, first=bad)
        with pytest.raises(ValueError):
            ITEM.branch("hidden").finish(bad)
