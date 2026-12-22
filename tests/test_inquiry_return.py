"""Causal boundaries for returning to a previously open question."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain.inquiry_return import revisit
from kristina_brain.preference_change import Position
from kristina_brain.self_inquiry import Tick, replay

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "inquiry_return.py"))
OWNER, day = DEMO["OWNER"], DEMO["day"]
episode, option = DEMO["episode"], DEMO["option"]
ROWS, CLOCK = DEMO["history"](), DEMO["ticks"]()
BEFORE, MEETING = ROWS[:-1], ROWS[-1]


def run(rows=ROWS, ticks=CLOCK):
    return revisit(OWNER, rows, ticks=ticks)


def test_old_question_survives_a_different_question_and_a_silent_month():
    # This last event does not change the frozen hypothesis's challenged status.
    original = replay(OWNER, BEFORE, ticks=CLOCK)
    assert replay(OWNER, ROWS, ticks=CLOCK) == original
    result = DEMO["experiment"]()
    first, later = result.returns
    assert first.origin.question == original[0].question
    assert first.grounds[0].event == "event-4"
    assert original[-1].question.kind == "exception"
    assert later.origin.question == original[1].question
    assert later.origin.asked_at == original[1].tick.at
    assert later.tick.at - later.origin.asked_at == timedelta(days=32)
    assert later.origin.study == OWNER
    assert [o.question for o in result.open_questions] == [e.question for e in original if e.question]
    assert {r.field: s for r, s in later.perspective.signs} == {"company": 0, "minutes_left": 0, "start_by": 1}
    assert [(r.event, r.version, r.basis) for r in later.grounds] == [("event-36", 1, "note-36")]
    assert later.origin.question.grounds[0].event == "event-4"


def test_time_and_redelivery_create_no_evidence():
    assert run(BEFORE, CLOCK[:6]) == run(BEFORE, (*CLOCK, Tick(day(4000), "free")))
    assert run(reversed(ROWS * 2), reversed(CLOCK * 2)) == run()
    with pytest.raises(ValueError):
        run(ticks=(*CLOCK, replace(CLOCK[35], trigger="cue")))


@pytest.mark.parametrize("trigger", ["prompt", "cue", None])
def test_nonfree_observation_cannot_be_reclaimed_later(trigger):
    clock = (*CLOCK[:35], replace(CLOCK[35], trigger=trigger), *CLOCK[36:])
    assert run(ticks=clock) == run(BEFORE)
    assert run(ticks=[replace(t, trigger=trigger) for t in CLOCK]).open_questions == ()


def test_no_assumed_ties_or_consent_from_missing_or_ambiguous_data():
    case = MEETING.case
    for invalid in (
        replace(case, other=case.actual),
        replace(case, other=case.other[:-1]),
        replace(case, other=(*case.other[:-1], ("company", "two"))),
        replace(case, free=None),
        replace(case, free=False),
    ):
        assert run((*BEFORE, replace(MEETING, case=invalid))) == run(BEFORE)
    assert run((*BEFORE, replace(MEETING, position=Position(None)))) == run(BEFORE)


def test_repetition_or_converging_explanations_cannot_separate_rivals():
    repeat = episode(36, "meeting", option("host", 90, 1), option("kristina", 10, 6), "b")
    agree = episode(36, "meeting", option("kristina", 90, 1), option("host", 10, 6), "a")
    for row in (repeat, agree):
        assert run((*BEFORE, row)) == run(BEFORE)


def test_late_judgment_and_reassessment_are_not_new_life_events():
    delayed = replace(MEETING, known_at=CLOCK[35].at)
    assert run((*BEFORE, delayed), CLOCK[:36]) == run(BEFORE)
    assert run((*BEFORE, delayed)) == run(BEFORE)
    unknown = replace(MEETING, position=Position(None))
    revised = replace(MEETING, version=2, basis="new-note", at=day(37), known_at=day(37))
    assert run((*BEFORE, unknown, revised)) == run(BEFORE)


def test_correction_retires_dependent_questions_without_erasing_history():
    correction = replace(ROWS[3], version=2, basis="withdrawal", at=day(20), known_at=day(20),
                         position=Position(None))
    result = run((*ROWS, correction))
    assert result.returns == run(BEFORE).returns
    assert result.returns[0].grounds[0].version == 1
    assert run().returns[-1].origin not in result.open_questions
    assert result.returns[0].origin in result.open_questions


def test_same_perspective_is_grouped_once_and_keeps_each_source():
    other = episode(37, "brunch", option("host", 30, 1), option("kristina", 30, 1), "b")
    assert run((*ROWS, other)) == run()
    together = run((*ROWS, other), (*CLOCK[:35], *CLOCK[36:]))
    first, last = together.returns
    assert first == run().returns[0]
    assert [(m.event, m.preferred_actual) for m in last.grounds] == [("event-36", True), ("event-37", False)]


def test_a_new_counterexample_revisits_an_exception_only_in_a_new_context():
    def alternative(context):
        return episode(36, context, option("host", 20, 4), option("kristina", 70, 1), "a")

    assert run((*BEFORE, alternative("concert"))) == run(BEFORE)
    last = run((*BEFORE, alternative("travel"))).returns[-1]
    assert last.origin.question.kind == "exception" and last.perspective.context == "travel"
    assert last.grounds[0].event == "event-36"


def test_a_pattern_can_be_questioned_by_a_later_counterexample():
    # Starting with four choices means a unique rule, then transfer, then a contrary choice.
    result = run(BEFORE, CLOCK[3:])
    visit, = result.returns
    assert visit.origin.question.kind == "pattern"
    assert visit.grounds[0].event == "event-6"
    assert [q.question.kind for q in result.open_questions] == ["pattern", "exception"]


def test_wrong_scope_and_source_are_rejected_only_when_visible():
    for change in ({"observer": "another"}, {"scope": "other"}, {"synthetic": False}):
        with pytest.raises(ValueError):
            revisit(replace(OWNER, **change), ROWS, ticks=CLOCK)
    invalid = replace(MEETING, case=replace(MEETING.case, act=replace(MEETING.case.act, synthetic=False)),
                      known_at=CLOCK[-1].at)
    assert run((*ROWS, invalid)) == run()
