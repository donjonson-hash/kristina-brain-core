"""A tentative explanation has neither the authority of a fact nor that of a personal judgment."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain.preference_change import Position
from kristina_brain.self_hypothesis import reflect
from kristina_brain.value_discovery import Rule

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "self_hypothesis.py"))
OWNER, day = DEMO["OWNER"], DEMO["day"]
ROWS, TICKS = DEMO["history"](), DEMO["CONTROL"]["ticks"]()
MEETING, END = ROWS[6], day(49)


def run(rows=ROWS, *, ticks=TICKS, at=END, views=()):
    return reflect(OWNER, rows, ticks=ticks, at=at, views=views)


def views():
    initial, = run(at=day(37))
    return DEMO["judgments"](initial.conjecture)


def test_later_predictions_cannot_accept_or_reject_the_explanation():
    first, doubt, support, accepted, challenged, rejected = DEMO["experiment"]()
    theory = first.conjecture
    assert theory.visit.origin.question.grounds[0].event == "event-4"
    assert theory.visit.grounds[0].event == "event-36"
    assert theory.focus == Rule("start_by", "role", 1)
    assert theory.exceptions == ("event-6",)
    assert first.position is None and not first.supporting and not first.opposing
    assert support.position == doubt.position == "doubt"
    assert [r.key for r in support.supporting] == ["event-40"]
    assert support.supporting[0].vote == -1  # The preferred alternative was not performed.
    assert challenged.position == accepted.position == "accept"
    assert [r.key for r in challenged.opposing] == ["event-45"]
    assert rejected.position == "reject" and rejected.conjecture == theory
    assert rejected.views[:2] == accepted.views and rejected.views == views()
    assert accepted.opposing == () and rejected.opposing == challenged.opposing
    assert run(at=day(3650))[0].position is None


def test_only_the_recorded_feature_is_used_and_no_field_name_is_hardcoded():
    def substitute(option):
        return tuple(("pages", 2 if value == OWNER.observer else 8) if field == "start_by"
                     else (field, value) for field, value in option)

    rows = [replace(row, case=replace(row.case, actual=substitute(row.case.actual),
                                     other=substitute(row.case.other))) for row in ROWS]
    result, = run(rows)
    assert result.conjecture.focus == Rule("pages", "number", -1)
    assert [r.key for r in result.opposing] == ["event-45"]


def test_cut_excludes_formation_and_later_judgments_until_known():
    assert run(at=TICKS[35].at) == ()
    assert run(at=day(37)) == run(ROWS[:7], ticks=TICKS[:36])
    pending = replace(views()[0], known_at=day(41))
    assert run(at=day(41), views=[pending]) == run(at=day(41))
    assert run(at=day(42), views=[pending])[0].position == "doubt"
    assert run(at=ROWS[-1].known_at)[0].opposing == ()


@pytest.mark.parametrize("trigger", ["cue", "prompt", None])
def test_external_or_unattested_origin_prevents_formation(trigger):
    clock = (*TICKS[:35], replace(TICKS[35], trigger=trigger), *TICKS[36:])
    assert run(ticks=clock) == ()
    with pytest.raises(ValueError):
        run(ticks=clock, views=views())


def test_repetition_uncontrolled_difference_and_simultaneous_opposition():
    case = MEETING.case
    for variation in (
        replace(case, context="lesson"),
        replace(case, actual=case.actual + (("cost", 1),), other=case.other + (("cost", 9),)),
        replace(case, other=case.other[:-1]),
        replace(case, free=None),
    ):
        assert run((*ROWS[:6], replace(MEETING, case=variation))) == ()
    opposed = DEMO["episode"](37, "other", case.actual, case.other, "b")
    assert run((*ROWS[:7], opposed), ticks=(*TICKS[:35], *TICKS[36:])) == ()


def test_no_reuse_of_learning_cases_or_confounders_in_follow_up():
    later = ROWS[-2]
    for case in (replace(later.case, context="meeting"),
                 replace(later.case, actual=DEMO["option"]("host", 35, 1)),
                 replace(later.case, free=False)):
        result, = run((*ROWS[:7], replace(later, case=case)))
        assert not result.supporting and not result.opposing and not result.stale


@pytest.mark.parametrize("index", [3, 6])
def test_corrections_retire_the_target_but_preserve_its_history(index):
    withdrawal = replace(ROWS[index], version=2, position=Position(None), basis="withdrawn",
                         at=day(46), known_at=day(47))
    rows = (*ROWS, withdrawal)
    opinions = views()
    assert run(rows, at=day(47), views=opinions) == run(at=day(47), views=opinions)
    stale, = run(rows, views=opinions[:2])
    assert stale.stale and stale.position is None and stale.views == opinions[:2]
    assert not stale.supporting and not stale.opposing
    with pytest.raises(ValueError):
        run(rows, views=opinions)


def test_late_prior_event_reopens_evidence_without_becoming_a_forecast():
    late = DEMO["episode"](20, "new", MEETING.case.actual, MEETING.case.other, "a")
    row = replace(late, known_at=day(43))
    result, = run((*ROWS[:7], row), views=views()[:2])
    assert result.stale and not result.supporting and result.position is None
    assert result.views[-1].stance == "accept"


def test_reassessing_a_later_choice_changes_only_its_evidence():
    later = ROWS[-2]
    change = replace(later, version=2, position=Position(frozenset({"a"})),
                     basis="new-studio-view", at=day(43), known_at=day(43))
    prior, = run(at=day(42), views=views())
    after, = run((*ROWS, change), at=day(44), views=views())
    assert prior.supporting == (later,) and not after.supporting
    assert after.opposing == (change,) and after.position == "accept"
    assert after.conjecture == prior.conjecture and not after.stale
    with pytest.raises(ValueError):
        run((*ROWS, change), views=[replace(views()[0], basis=later.basis)])


def test_no_transfer_to_forged_target_or_another_person_or_source():
    opinion = views()[0]
    with pytest.raises(ValueError):
        replace(opinion, author="visitor")
    for forged in (replace(opinion.target, focus=Rule("company", "number", -1)),
                   replace(opinion.target, snapshot=opinion.target.snapshot[:-1])):
        with pytest.raises(ValueError):
            run(views=[replace(opinion, target=forged)])
    for change in ({"scope": "elsewhere"}, {"synthetic": False}, {"observer": "other"}):
        with pytest.raises(ValueError):
            reflect(replace(OWNER, **change), ROWS, ticks=TICKS, at=day(49), views=[opinion])


def test_conflicting_skipped_backdated_and_recycled_views_fail_closed():
    first, second, third = views()
    with pytest.raises(ValueError):
        replace(first, at=first.target.formed_at)
    with pytest.raises(ValueError):
        replace(first, version=True)
    for invalid in (
        (first, third),
        (first, replace(first, stance="accept", basis="other")),
        (first, replace(second, basis=first.basis)),
        (replace(first, known_at=second.at + timedelta(hours=1)), second),
        (replace(first, basis=MEETING.key),),
        (replace(first, basis=MEETING.basis),),
    ):
        with pytest.raises(ValueError):
            run(views=invalid)


def test_replay_is_order_independent_and_versions_count_once():
    opinions = views()
    assert run(reversed(ROWS * 2), ticks=reversed(TICKS * 2), views=reversed(opinions * 2)) == run(views=opinions)
