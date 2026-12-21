"""Paired event and attribution checks; no live history."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from kristina_brain.affect_shadow import Assessment, Episode, project, relax
from kristina_brain.emotions import FAST_STATE_KEYS

AT = datetime(2026, 1, 1, tzinfo=UTC)
BASE = dict.fromkeys(FAST_STATE_KEYS, 0.5)
SELF = Assessment("worry", 0.7, "writer", cause="incident", focus="writer")
EVENT = Episode("pair", "once", AT, (SELF,))


def replay(*events, initial=BASE, hours=0, **params):
    return project(events, scope="pair", observer="writer", start=AT, end=AT+timedelta(hours=hours),
                   initial=initial, baseline=BASE, **params)


def test_same_legacy_delta_retains_distinct_reasons_and_targets():
    redirected = Assessment("anger", 0.7, "writer", focus="reader", aimed_at_self=False)
    original = replay(EVENT)
    other = replay(replace(EVENT, parts=(redirected,)))
    assert original.state == other.state
    assert original.traces[0].part.focus == "writer" and other.traces[0].part.focus == "reader"
    assert (redirected.normalized, redirected.final, redirected.reason) == (
        "frustration", "concern", "not_aimed_at_self")
    assert replace(redirected, aimed_at_self=None).final == "frustration"


def test_missing_unknown_and_reported_speech_are_not_explicit_neutral():
    for p in (replace(SELF, raw=None), replace(SELF, raw="unmapped"), replace(SELF, intensity=None),
              replace(SELF, experiencer="reader"), replace(SELF, confidence=0)):
        result = replay(replace(EVENT, parts=(p,)))
        assert result.state == BASE and not result.traces
    assert replay(replace(EVENT, parts=(replace(SELF, raw="neutral"),))).state["loneliness"] < 0.5


def test_mixed_reactions_one_budget_one_event_no_cross_scope_or_conflicting_replay():
    both = replace(EVENT, parts=(Assessment("warmth", 1, "writer"), Assessment("frustration", 1, "writer")))
    result = replay(both, both)
    assert result.unique_events == 1 and sum(t.weight for t in result.traces) == 1
    assert result.state["anxiety"] == 0.5 and len(result.traces) == 2
    assert result.state == replay(replace(both, parts=both.parts[::-1])).state
    for bad in (EVENT, replace(both, scope="other"), replace(both, at=AT+timedelta(seconds=1))):
        with pytest.raises(ValueError):
            replay(both, bad)


def test_time_partition_does_not_change_state_and_directional_capacity_is_optional():
    first = replay(EVENT, hours=2)
    whole = replay(EVENT, hours=8)
    assert replay(initial=first.state, hours=6).state == pytest.approx(whole.state)
    assert whole.traces[0].residual == pytest.approx(0.7 * 0.88**8)
    assert relax(0.9, 0.5, 1) == pytest.approx(0.852)
    high = {**BASE, "anxiety": 0.99}
    assert replay(EVENT, initial=high).state["anxiety"] == 1
    assert 0.99 < replay(EVENT, initial=high, attenuate=True).state["anxiety"] < 1
    with pytest.raises(ValueError):
        replay(EVENT, initial={**BASE, "energy": float("nan")})
