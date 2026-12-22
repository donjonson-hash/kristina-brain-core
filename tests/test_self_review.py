"""Prospective tests. No supplied View, stance, or label for the desired interpretation."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain.preference_change import Position
from kristina_brain.self_hypothesis import reflect
from kristina_brain.self_inquiry import Tick
from kristina_brain.self_review import Observed, predict, review

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "self_review.py"))
OWNER, day, CLOCK = DEMO["OWNER"], DEMO["day"], DEMO["CLOCK"]
BASE, ROWS = DEMO["BASE"], DEMO["CONTROL"]["history"]()
STUDIO, TRIP, GALLERY = DEMO["opportunities"]()
PLANS = tuple(DEMO["freeze"](scene, rows) for scene, rows in zip(
    (STUDIO, TRIP, GALLERY), (BASE, ROWS[:-1], ROWS), strict=True))
FACTS = (Observed(ROWS[-2].case, day(40)), Observed(ROWS[-1].case, day(45)),
         DEMO["observe"](GALLERY, 50, own=False))
END = day(51)


def run(*, rows=ROWS, ticks=CLOCK, plans=PLANS, facts=FACTS, at=END):
    return review(OWNER, rows, ticks=ticks, forecasts=plans, observations=facts, at=at)


def test_action_is_visible_before_hindsight_and_does_not_supply_an_answer():
    pending, = run(at=day(40))
    assert pending.forecast.expected == "b" and pending.mismatch is None and pending.observed is None
    observed, = run(at=CLOCK[-3].at)
    assert observed.observed.case.act.aim == "a" and observed.mismatch and observed.question is None
    asked, = run(at=ROWS[-2].known_at)
    assert asked.question == CLOCK[-3] and asked.current is None
    assert run(at=day(44))[0].current is None
    assert run(at=day(45) + timedelta(minutes=31))[0].current == "doubt"


def test_two_identical_mismatches_can_have_different_readings_without_creating_views():
    studio, trip, gallery = DEMO["experiment"]()
    assert all(s.mismatch for s in (studio, trip, gallery))
    assert studio.assessment.comparison.vote == -1 and trip.assessment.comparison.vote == 1
    assert studio.current == "doubt" and trip.current == "disagreement"
    assert gallery.question is not None and gallery.current is None
    assert run(at=day(3650)) == (studio, trip, gallery)
    state, = reflect(OWNER, ROWS, ticks=CLOCK, at=END)
    assert not state.views and state.position is None


def test_counterfactual_changes_only_the_later_act():
    baseline = DEMO["experiment"]()
    own, follow = DEMO["experiment"](own_trip=True)
    assert own.current == "agreement" and not follow.mismatch and follow.question is None
    assert own.forecast == baseline[0].forecast and own.observed == baseline[0].observed
    assert own.assessment.comparison == baseline[0].assessment.comparison
    first, second, last = DEMO["experiment"](own_gallery=True)
    assert first == baseline[0] and second.current == "doubt"
    assert second.question == baseline[1].question and not last.mismatch


def test_no_winner_leakage_or_position_bias_and_no_confounder():
    reverse = replace(STUDIO, first=STUDIO.second, second=STUDIO.first)
    assert predict(reverse, BASE, ticks=CLOCK).expected == PLANS[0].expected
    assert predict(STUDIO, ROWS, ticks=CLOCK) == PLANS[0]
    assert predict(STUDIO, BASE[:-1], ticks=CLOCK) is None
    for facts in (STUDIO.first.facts[:-1], STUDIO.second.facts, DEMO["option"]("host", 50, 1)):
        scene = replace(STUDIO, first=replace(STUDIO.first, facts=facts))
        assert predict(scene, BASE, ticks=CLOCK) is None


@pytest.mark.parametrize("origin", ["prompt", "cue", None])
def test_later_free_tick_cannot_relabel_a_prompted_question_or_answer(origin):
    for when in (CLOCK[-3].at, CLOCK[-2].at):
        ticks = [replace(t, trigger=origin) if t.at == when else t for t in CLOCK]
        ticks.append(Tick(when + timedelta(minutes=1), "free"))
        first = run(ticks=ticks)[0]
        assert first.mismatch and first.current is None
        assert (first.question is None) == (when == CLOCK[-3].at)


def test_no_new_comparison_or_no_later_receipt_means_no_inference():
    assert run(rows=BASE)[0].current is None
    assert run(facts=(FACTS[0], FACTS[2]))[0].current is None
    unknown = replace(ROWS[-2], position=Position(None))
    assert run(rows=(*BASE, unknown, ROWS[-1]))[0].current is None
    delayed = replace(ROWS[-2], known_at=TRIP.at)
    assert run(rows=(*BASE, delayed, ROWS[-1]))[0].current is None
    # A simultaneous next opportunity cannot be selected by its ID or eventual result.
    tie = DEMO["freeze"](replace(GALLERY, at=TRIP.at), ROWS[:-1])
    assert run(plans=(*PLANS[:2], tie))[0].current is None


@pytest.mark.parametrize("free", [False, None])
def test_absence_of_freedom_blocks_both_uses_of_the_act(free):
    constrained = replace(FACTS[1], case=replace(FACTS[1].case, free=free))
    first, second, _ = run(rows=ROWS[:-1], facts=(FACTS[0], constrained, FACTS[2]))
    assert first.question is not None and first.current is None
    assert second.observed == constrained and second.mismatch is None and second.question is None


def test_revised_preference_does_not_change_the_forecast_action_or_old_reading():
    later = replace(ROWS[-2], version=2, basis="revision", at=day(46), known_at=day(47),
                    position=Position(frozenset({"a"})))
    log = (*ROWS, later)
    assert run(rows=log, at=day(47)) == run(at=day(47))
    original, updated = run()[0], run(rows=log)[0]
    assert updated.superseded and updated.current is None
    assert updated.assessment == original.assessment and updated.question == original.question
    assert updated.forecast == original.forecast and updated.observed == original.observed


def test_withdrawn_origin_retires_reading_without_erasing_the_historical_mismatch():
    row = replace(BASE[-1], version=2, basis="withdrawal", at=day(52), known_at=day(52), position=Position(None))
    past = run()[0]
    now = run(rows=(*ROWS, row), at=day(53))[0]
    assert now.superseded and now.current is None and now.assessment == past.assessment
    assert now.mismatch == past.mismatch and now.question == past.question
    assert predict(replace(GALLERY, at=day(53), event="new"), (*ROWS, row), ticks=CLOCK) is None


def test_reject_forgery_wrong_recipient_outcome_rewrite_and_postdiction():
    plan = PLANS[0]
    for altered in (replace(plan, expected="a"), replace(plan, scene=replace(STUDIO, recipient="other")),
                    replace(plan, scene=replace(STUDIO, at=day(40))),
                    replace(plan, scene=replace(STUDIO, study=replace(OWNER, synthetic=False))),
                    replace(plan, theory=replace(plan.theory, snapshot=plan.theory.snapshot[:-1]))):
        with pytest.raises(ValueError):
            run(plans=(altered, *PLANS[1:]))
    alternative = DEMO["observe"](STUDIO, 40, own=True)
    with pytest.raises(ValueError):
        run(facts=(alternative, *FACTS[1:]))
    with pytest.raises(ValueError):
        run(facts=(alternative, *FACTS))


def test_repeated_inputs_are_idempotent_and_future_conflicts_invisible():
    assert run(rows=reversed(ROWS * 2), ticks=reversed(CLOCK * 2), plans=reversed(PLANS * 2),
               facts=reversed(FACTS * 2)) == run()
    hidden = replace(FACTS[0], known_at=END)
    assert run(facts=(*FACTS, hidden)) == run()
    with pytest.raises(ValueError):
        run(ticks=(*CLOCK, replace(CLOCK[-1], trigger="prompt")))
