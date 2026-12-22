"""Interactions between private expression, a wish to tell, and later recipient choice."""
from dataclasses import replace
from unittest.mock import Mock

import pytest

from kristina_brain.disclosure import group_windows
from kristina_brain.private_expression import Audience, Intent, Resolution

NOTE = Intent("writer", "dream", "yes", "no")
ONE = Audience("writer", "dream", ("a", "b"), "selected", ("b",))


def test_names_stay_unread_until_explicit_interest_in_telling():
    ask = Mock(side_effect=AssertionError("premature name lookup"))
    for share, expected, private in (("no", "private", True), ("later", "deferred", None),
                                     (None, "unknown", None)):
        intent = replace(NOTE, share=share)
        result = intent.resolve(ask)
        assert intent.for_self is private
        assert result.outcome == expected and result.observations() == ()
        with pytest.raises(ValueError):
            Resolution(intent, ONE)
    ask.assert_not_called()
    assert replace(NOTE, express="no").for_self is False


def test_oral_story_needs_no_note_and_unselected_friend_gets_no_refusal():
    ask = Mock(return_value=ONE)
    result = replace(NOTE, express="no", share="yes").resolve(ask)
    ask.assert_called_once_with()
    assert result.outcome == "selected" and result.intent.for_self is False
    (recipient, observation), = result.observations()
    assert recipient == "b"
    assert (observation.scope, observation.window_id, observation.topic) == ("writer", "dream", "private")
    window, = group_windows([observation])
    assert window.status == "shared" and window.delivered is None and not window.replied


def test_a_later_withdrawal_or_delay_preserves_the_initial_wish():
    intent = replace(NOTE, share="yes")
    for action, expected in (("nobody", "withdrawn"), ("later", "audience_deferred"), (None, "pending")):
        decision = replace(ONE, selection=action, chosen=()) if action else None
        result = intent.resolve(Mock(return_value=decision))
        assert result.intent.share == "yes" and result.intent.express == "yes"
        assert result.outcome == expected and result.observations() == ()


def test_one_episode_can_have_two_recipients_but_no_duplicate_or_unoffered_ids():
    both = replace(ONE, chosen=("b", "a"))
    rows = replace(NOTE, share="yes").resolve(lambda: both).observations()
    assert len(rows) == 2 and {person for person, _ in rows} == {"a", "b"}
    assert all(row.choice == "share" and row.delivered is None for _, row in rows)
    for invalid in ({"chosen": ("a", "a")}, {"chosen": ("a", "c")}, {"chosen": ()},
                    {"selection": "nobody"}, {"selection": "later"}, {"offered": ("b", "b")}):
        with pytest.raises(ValueError):
            replace(ONE, **invalid)


def test_cannot_reuse_a_selection_across_scope_or_episode():
    consent = replace(NOTE, share="yes")
    for stale in (replace(ONE, event_id="other"), replace(ONE, scope="someone_else")):
        with pytest.raises(ValueError):
            consent.resolve(Mock(return_value=stale))
