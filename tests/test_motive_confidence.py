"""Confidence in a conditional prediction is not an edit to personal experience."""

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.motive_confidence import assess, freeze


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_confidence

    return motive_confidence


@pytest.fixture
async def trial(demo):
    acts, args = await demo.learning.series("distance")
    return acts, args, demo.scenario(acts, "counterexample")


def claim(demo, rows, count=1):
    cut = rows[count - 1].outcome.assessment.known_at + demo.GAP
    return freeze(demo.learning.TOPIC, "distance", demo.ROUTINE, rows[:count], at=cut)


def test_strict_cuts_counterexample_and_original_ledger(demo, trial):
    _, args, rows = trial
    prediction = claim(demo, rows)
    assert prediction.positive is False
    assert freeze(prediction.topic, prediction.side, prediction.context, rows, at=prediction.at) == prediction
    base = demo.learning.decide(**args, outcomes=[r.outcome for r in rows])
    stamps = [r.outcome.assessment.known_at for r in rows]
    assert assess(prediction, rows, at=stamps[1]).confidence is None
    assert assess(prediction, rows, at=stamps[2]).confidence == 0.5
    before = assess(prediction, rows, at=stamps[-1])
    after = assess(prediction, rows, at=stamps[-1] + demo.GAP)
    assert before.confidence == pytest.approx(2 / 3) and before.finding == "supported"
    assert (after.supporting, after.opposing, after.confidence, after.finding) == (2, 1, 0.25, "mixed")
    assert after.forecast == before.forecast and after.forecast.grounds[0].evidence[0].value == -1
    assert demo.learning.decide(**args, outcomes=[r.outcome for r in rows]) == base
    with pytest.raises(FrozenInstanceError):
        before.forecast.context = "changed"


def test_same_assessments_same_weight_but_different_scope_for_inference(demo, trial):
    acts, args, rows = trial
    other = demo.scenario(acts, "exception")
    assert [r.outcome for r in rows] == [r.outcome for r in other]
    cut = args["fact"].source.occurred_at
    prediction = claim(demo, rows)
    assert assess(prediction, rows, at=cut).confidence == 0.25
    for replacement in (other[-1], replace(rows[-1], context=None), replace(rows[-1], origin=None),
                        demo.case(acts[-1], None), demo.case(acts[-1], 0)):
        report = assess(prediction, [*rows[:-1], replacement], at=cut)
        assert report.confidence == pytest.approx(2 / 3) and report.opposing == 0


def test_exact_copies_and_multiple_acts_in_one_situation_have_one_vote(demo, trial):
    acts, args, rows = trial
    cut = args["fact"].source.occurred_at
    prediction = claim(demo, rows)
    shared = demo.scenario(acts, "shared_origin")
    result = assess(prediction, shared, at=cut)
    assert result == assess(prediction, reversed(shared + shared), at=cut)
    assert (result.supporting, result.opposing, result.confidence) == (1, 1, 0)
    shared[-1] = replace(shared[-1], origin=shared[1].origin)
    conflict = assess(prediction, shared, at=cut)
    assert conflict.finding == "mixed" and conflict.conflicting == 1 and conflict.confidence == 0
    own = [rows[0], replace(rows[-1], origin=rows[0].origin)]
    assert assess(prediction, own, at=cut).finding == "untested"


def test_counterexample_can_be_reviewed_or_withdrawn_once(demo, trial):
    acts, args, rows = trial
    cut = args["fact"].source.occurred_at
    prediction = claim(demo, rows)
    correction = demo.case(acts[-1], -1, version=2)
    withdrawal = demo.case(acts[-1], None, version=3)
    updated = [*rows, correction, withdrawal]
    assert assess(prediction, updated, at=correction.outcome.assessment.known_at).confidence == 0.25
    revised = assess(prediction, updated, at=withdrawal.outcome.assessment.known_at)
    assert revised.supporting == 3 and revised.confidence == 0.75
    assert assess(prediction, updated, at=cut).confidence == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="consecutive"):
        assess(prediction, [*rows, withdrawal], at=cut)
    with pytest.raises(ValueError, match="relabel"):
        assess(prediction, [*rows, replace(correction, origin="other")], at=cut)


def test_revised_foundation_requires_a_new_forecast(demo, trial):
    acts, args, rows = trial
    old = claim(demo, rows)
    updated = [*rows, demo.case(acts[0], 1, version=2)]
    cut = updated[-1].outcome.assessment.known_at + demo.GAP
    review = assess(old, updated, at=cut)
    assert review.stale and review.confidence is None and review.finding == "stale"
    assert review.forecast.positive is False and review.forecast.grounds[0].evidence[0].version == 1
    new = freeze(old.topic, old.side, old.context, updated, at=cut)
    assert new.positive is True and new.grounds[0].evidence[0].version == 2
    assert assess(new, updated, at=args["fact"].source.occurred_at).finding == "mixed"
    with pytest.raises(ValueError, match="altered"):
        assess(old, rows[1:], at=cut)
    with pytest.raises(ValueError, match="altered"):
        assess(old, [replace(rows[0], origin="new")], at=cut)


def test_unformed_or_untested_and_no_hindsight_on_an_ongoing_pair(demo, trial):
    acts, args, rows = trial
    cut = args["fact"].source.occurred_at
    tied = [rows[0], demo.case(acts[1], 1)]
    uncertain = claim(demo, tied, count=2)
    assert uncertain.positive is None and assess(uncertain, tied, at=cut).finding == "unformed"
    weak = [demo.case(acts[0], -0.01), demo.case(acts[1], 1)]
    assert claim(demo, weak).positive is False
    assert assess(claim(demo, weak), weak, at=cut).finding == "opposed"
    # The second pair began before or at the forecast, although its result arrived later.
    start = acts[1].trace.decision.fact.source.occurred_at
    for moment in (start, start + timedelta(minutes=10)):
        forecast = freeze(uncertain.topic, uncertain.side, uncertain.context, tied, at=moment)
        audit = assess(forecast, tied, at=cut)
        assert audit.confidence is None and audit.finding == "untested"


async def test_direction_identity_source_time_and_input_types(demo, trial):
    acts, args, rows = trial
    cut = args["fact"].source.occurred_at
    prior = claim(demo, rows)
    contact, _ = await demo.learning.series("contact")
    unrelated = demo.case(contact[-1], 1)
    assert assess(prior, [rows[0], unrelated], at=cut).confidence is None
    with pytest.raises(ValueError, match="different personal context"):
        freeze(replace(prior.topic, recipient="other"), prior.side, prior.context, rows, at=cut)
    with pytest.raises(ValueError, match="before"):
        replace(rows[0], tagged_at=acts[0].decision.experience.view.at)
    with pytest.raises(ValueError, match="typed"):
        assess(prior, [rows[0], "repeated statement"], at=cut)
    with pytest.raises(ValueError):
        assess(prior, rows, at=prior.at)
    with pytest.raises(ValueError):
        assess(prior, rows, at=cut.replace(tzinfo=None))
