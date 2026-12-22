"""Private value, prospective willingness and affect must be independently observable."""
import runpy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain import AI_COMPANION_PACK
from kristina_brain.personal_value import Perspective, Priority, reflect

DEMO = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "personal_value.py"))
WALK, KEPT, SCENE = DEMO["WALK"], DEMO["KEPT"], DEMO["SCENE"]
START, CUT = DEMO["START"], DEMO["CUT"]
FIRST = Perspective(WALK, "chris", 1, "note-1", START + timedelta(hours=1),
                    (Priority("curiosity", 1, 0.8, 0.6, 0.5),), 0.25)


def evaluate(*history, at=CUT, feeling="warmth"):
    return reflect(WALK, SCENE["reactions"](WALK, feeling), history, at=at, initial=DEMO["BASE"],
                   baseline=DEMO["BASE"], profile=AI_COMPANION_PACK)


def test_a_valued_difficult_choice_does_not_oblige_repetition():
    yes, no = DEMO["testimony"](0.35), DEMO["testimony"](0.70)
    assert yes.valence.score == no.valence.score < 0
    assert yes.personal_value == no.personal_value == pytest.approx(0.6)
    assert yes.cost_limit == no.cost_limit == pytest.approx(0.48)
    assert yes.would_repeat is True and no.would_repeat is False
    assert DEMO["testimony"](0.48).would_repeat is True
    with pytest.raises(ValueError):
        no.farewell_experience()


def test_affect_and_approval_do_not_infer_private_value_or_create_a_vote():
    for feeling in ("warmth", "frustration"):
        missing = evaluate(feeling=feeling)
        assert missing.valence.score and missing.personal_value is None and missing.would_repeat is None
        assert missing.farewell_experience() is None
        only_kept = missing.farewell_experience(KEPT)
        assert only_kept.kept_promise and only_kept.would_repeat is None
        report = evaluate(FIRST, feeling=feeling)
        assert report.personal_value == 0.8 and report.would_repeat is True
    assert DEMO["walk"](change=True, alex="frustration") == DEMO["walk"](change=True)


def test_past_and_prospective_judgments_are_not_proxies_for_each_other():
    def score(past, future, limit=0.5, cost=0.25):
        return evaluate(replace(FIRST, priorities=(Priority("goal", 1, past, future, limit),), expected_cost=cost))

    assert score(1, -0.1).would_repeat is False
    assert score(-1, 1).would_repeat is True
    assert score(None, 1).personal_value is None and score(None, 1).would_repeat is True
    assert score(1, None).personal_value == 1 and score(1, None).would_repeat is None
    assert score(1, 1, limit=None).would_repeat is None
    assert score(1, 1, cost=None).would_repeat is None
    assert score(1, 1, limit=0.1).would_repeat is False
    assert score(1, 1, limit=0.6).would_repeat is True


def test_only_goals_advanced_by_the_action_can_justify_its_cost():
    positive = Priority("explore", 0.5, 1, 1, 0.1)
    opposing = Priority("privacy", 0.5, -1, -0.5, 1)
    conflict = evaluate(replace(FIRST, priorities=(positive, opposing)))
    assert conflict.personal_value == 0 and conflict.future_value == 0.25
    assert conflict.cost_limit == pytest.approx(0.025) and conflict.would_repeat is False
    assert conflict.cost_limit == evaluate(replace(FIRST, priorities=(replace(opposing, limit=None), positive))).cost_limit
    tie = evaluate(replace(FIRST, priorities=(positive, replace(opposing, future=-1))))
    assert tie.reason == "balanced" and tie.would_repeat is None
    incomplete = evaluate(replace(FIRST, priorities=(positive, replace(opposing, future=None))))
    assert incomplete.future_value is None and incomplete.would_repeat is None


def test_new_grounds_change_only_later_cuts_and_silence_never_resolves_unknowns():
    later = replace(FIRST, version=2, known_at=START + timedelta(hours=8), basis="note-2", expected_cost=0.9)
    before = evaluate(later, FIRST, at=later.known_at)
    assert before.perspective == FIRST and before.would_repeat
    revised = evaluate(FIRST, later, later)
    assert revised == evaluate(later, FIRST)
    assert revised.would_repeat is False and revised.valence == before.valence
    assert revised.farewell_experience(KEPT).known_at == later.known_at
    withdrawn = replace(later, version=3, basis="note-3", known_at=CUT, priorities=())
    future = evaluate(FIRST, later, withdrawn, at=CUT + timedelta(days=3650))
    assert future.personal_value is None and future.would_repeat is None
    assert before.would_repeat and before.personal_value == revised.personal_value


def test_rejects_another_author_scope_outcome_or_unfounded_rewrite():
    with pytest.raises(ValueError):
        replace(FIRST, author="alex")
    with pytest.raises(ValueError):
        replace(FIRST, known_at=START - timedelta(seconds=1))
    with pytest.raises(ValueError):
        replace(FIRST, priorities=FIRST.priorities * 2)
    for change in ({"synthetic": False}, {"recipient": "other"}, {"event": replace(WALK.event, scope="other")}):
        other = replace(WALK, **change)
        with pytest.raises(ValueError):
            evaluate(replace(FIRST, action=other))
        with pytest.raises(ValueError):
            evaluate(FIRST).farewell_experience(replace(KEPT, activity=other))
    for bad in (replace(FIRST, expected_cost=0), replace(FIRST, version=3, basis="gap", known_at=KEPT.known_at),
                replace(FIRST, version=2, known_at=START + timedelta(hours=2)),
                replace(FIRST, version=2, basis="same-time")):
        with pytest.raises(ValueError):
            evaluate(FIRST, bad)
    for invalid in (True, float("nan"), float("inf"), -1, 1.1):
        with pytest.raises(ValueError):
            replace(FIRST, expected_cost=invalid)


async def test_pleasant_experience_can_lose_value_without_changing_fulfilment_or_disclosure():
    fact, view = await SCENE["observation"]()
    first = DEMO["walk"](change=False)
    later = DEMO["walk"](change=True)
    assert first.valence.score == later.valence.score > 0
    assert first.personal_value > 0 > later.personal_value
    assert first.would_repeat is True and later.would_repeat is False
    before, after = first.farewell_experience(KEPT), later.farewell_experience(KEPT)
    assert first.farewell_experience(replace(KEPT, kept=False)).would_repeat
    assert first.farewell_experience(replace(KEPT, known_at=CUT)).kept_promise is None
    for row, preference, wish in ((before, 2 / 3, "plan_route"), (after, 1 / 3, None)):
        result = SCENE["decide"](fact, view, [row, row])
        route = next(s for s in result.scores if s.aim == "plan_route")
        assert result.wish == wish and route.preference == pytest.approx(preference)
        assert route.repeat_count == route.outcome_count == 1 and route.forecast == pytest.approx(2 / 3)
        assert result.evidence_ids == ("walk",) and not result.decision.intent.allowed
    with pytest.raises(ValueError):
        SCENE["decide"](fact, view, [before, after])


def test_no_fixed_preference_for_sacrifice_or_for_self_protection():
    truth = DEMO["testimony"](0.35)
    safety = DEMO["testimony"](0.35, truth_weight=0.25)
    assert truth.valence == safety.valence
    assert truth.perspective.expected_cost == safety.perspective.expected_cost
    assert truth.personal_value == pytest.approx(0.6)
    assert safety.personal_value == pytest.approx(-0.2)
    assert truth.would_repeat and safety.would_repeat is False
