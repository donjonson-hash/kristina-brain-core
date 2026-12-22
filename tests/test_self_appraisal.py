"""Controlled comparisons of private appraisals. No language model or live store."""
import runpy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.affect_shadow import Assessment, Episode
from kristina_brain.self_appraisal import Activity, Fulfilment, Observation

DEMO = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "chris_farewell.py"))
appraise = DEMO["evaluate"]
START, reactions = DEMO["START"], DEMO["reactions"]
MORNING = START - timedelta(hours=14)
WALK = Activity(Episode("scene", "walk", MORNING, ()), "chris", "alex", True, "plan_route")
KEPT = Fulfilment(WALK, MORNING + timedelta(minutes=1), True)


def test_praise_and_fulfilment_cannot_determine_a_private_preference():
    for own, preferred in (("warmth", True), ("frustration", False), (None, None)):
        results = []
        for alex in ("warmth", "frustration"):
            for kept in (True, False):
                cut = appraise(WALK, reactions(WALK, own, alex=alex), at=START, outcome=replace(KEPT, kept=kept))
                assert cut.would_repeat is preferred
                assert cut.experience.kept_promise is kept
                results.append(cut.value)
        assert len(set(results)) == 1


def test_late_evidence_has_no_retroactive_vote_and_only_one_current_vote():
    first, later = reactions(WALK, "warmth", evening="frustration", intensity=0.4)
    late = replace(later, known_at=later.known_at + timedelta(hours=1))
    rows = [late, first, first, late]
    noon = appraise(WALK, rows, at=late.known_at, outcome=KEPT)
    evening = appraise(WALK, rows, at=START, outcome=KEPT)
    assert noon.would_repeat is True and evening.would_repeat is False
    assert noon.experience.kept_promise and evening.experience.kept_promise
    assert evening.experience.known_at == late.known_at
    assert evening == appraise(WALK, [first, late], at=START, outcome=KEPT)
    assert noon == appraise(WALK, [first], at=START + timedelta(days=3650), outcome=KEPT)
    with pytest.raises(ValueError):
        appraise(WALK, [first, later, late], at=START)


def test_fulfilment_and_private_appraisal_can_arrive_in_either_order():
    first, = reactions(WALK, "warmth")
    early = appraise(WALK, [first], at=KEPT.known_at, outcome=KEPT)
    assert early.would_repeat and early.experience.kept_promise is None
    delayed = replace(first, known_at=START)
    just_kept = appraise(WALK, [delayed], at=START, outcome=KEPT)
    assert just_kept.experience.kept_promise and just_kept.would_repeat is None
    assert appraise(WALK, [delayed], at=START).experience is None
    assert appraise(WALK, [delayed], at=START + timedelta(seconds=1), outcome=KEPT).would_repeat


def test_disagreement_inside_deadband_is_unknown_and_not_a_negative():
    noon, evening = DEMO["retrospective"]()
    assert noon.would_repeat
    assert evening.value == pytest.approx(-0.01) and evening.would_repeat is None
    assert evening.experience.kept_promise and evening.experience.would_repeat is None
    assert DEMO["retrospective"](irritation=0.2)[1].would_repeat is True
    assert DEMO["retrospective"](warmth=0.4)[1].would_repeat is False


def test_drift_no_op_and_mixed_causes_are_not_new_evidence():
    first, = reactions(WALK, "warmth")
    original = appraise(WALK, [first], at=START)
    for parts in ((), (Assessment("concern", 0.0, "chris", cause="walk"),),
                  (Assessment("warmth", 0.9, "chris", cause="walk"),
                   Assessment("frustration", 0.9, "chris", cause="different")),
                  (Assessment("frustration", 1.0, "chris", cause="walk", focus="other"),)):
        event = Episode("scene", "later", MORNING + timedelta(hours=6), parts)
        later = Observation(WALK, event, event.at)
        assert appraise(WALK, [later], at=START).value is None
        assert appraise(WALK, [first, later], at=START) == original


def test_misbound_observations_and_future_results_cannot_be_attached():
    first, = reactions(WALK, "warmth")
    for field in ({"recipient": "someone"}, {"synthetic": False}, {"aim": "write_first"}):
        other = replace(WALK, **field)
        with pytest.raises(ValueError):
            appraise(other, [first], at=START)
        with pytest.raises(ValueError):
            appraise(WALK, [first], at=START, outcome=replace(KEPT, activity=other))
    with pytest.raises(ValueError):
        appraise(WALK, [replace(first, event=replace(first.event, scope="other"))], at=START)
    with pytest.raises(ValueError):
        replace(first, known_at=MORNING - timedelta(seconds=1))
    with pytest.raises(ValueError):
        replace(KEPT, activity=replace(WALK, aim="pause"))


async def test_evening_reassessment_changes_preference_once_but_never_promise_forecast():
    fact, view = await DEMO["observation"]()
    estimates = []
    for options in ({"irritation": 0.2}, {}, {"warmth": 0.4}):
        _, evening = DEMO["retrospective"](**options)
        formation = DEMO["decide"](fact, view, [evening.experience] * 2)
        assert formation.evidence_ids == ("walk",)
        assert not formation.decision.intent.allowed
        score = next(s for s in formation.scores if s.aim == "plan_route")
        assert score.outcome_count == 1 and score.forecast == pytest.approx(2 / 3)
        estimates.append((score.repeat_count, score.preference, formation.wish))
    assert estimates == [(1, 2 / 3, "plan_route"), (0, 0.5, None), (1, 1 / 3, None)]


def test_hidden_early_event_does_not_leak_through_a_later_saturated_state():
    early, = reactions(WALK, "warmth")
    hidden = replace(early, known_at=START)
    visible = replace(early, event=replace(early.event, event_id="second", at=MORNING + timedelta(minutes=1)),
                      known_at=MORNING + timedelta(minutes=2))
    initial = dict(DEMO["BASE"], happiness=0.95, anxiety=0.02, loneliness=0.01, irritation=0.02)
    standalone = appraise(WALK, [visible], at=START, initial=initial)
    assert appraise(WALK, [hidden, visible], at=START, initial=initial) == standalone
    unrelated = replace(early, event=replace(early.event, parts=(
        Assessment("warmth", 1.0, "chris", cause="other"),
    )))
    assert appraise(WALK, [unrelated, visible], at=START, initial=initial) == standalone
    revised = appraise(WALK, [visible, hidden], at=START + timedelta(seconds=1), initial=initial)
    assert len(revised.contributions) == 2
    assert dict(revised.contributions)["second"] < standalone.value
