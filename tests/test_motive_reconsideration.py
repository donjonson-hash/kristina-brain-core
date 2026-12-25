"""Private error review must not teach itself from its own counterexample."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from kristina_brain.motive_reconsideration import reconsider
from kristina_brain.self_inquiry import Tick


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_reconsideration

    return motive_reconsideration


@pytest.fixture
async def trial(demo):
    acts, args = await demo.prior.learning.series("distance")
    return acts, args["fact"].source.occurred_at


@pytest.mark.parametrize("side", ["distance", "contact"])
@pytest.mark.parametrize("name,positive", [("qualified", True), ("reversed", False)])
async def test_two_strictly_later_conditions_needed_for_a_narrower_forecast(demo, side, name, positive):
    acts, args = await demo.prior.learning.series(side)
    original, rows, ticks = demo.setup(acts, name)
    outcomes = tuple(r.outcome for r in rows)
    old_choice = demo.prior.learning.decide(**args, outcomes=outcomes)
    cut = args["fact"].source.occurred_at
    assert reconsider(original, rows, ticks=ticks, at=ticks[0].at).current is None
    early = reconsider(original, rows, ticks=ticks, at=ticks[-1].at)
    assert early.current.finding == "possible_error" and not early.current.trials
    assert early.current.alternative.predict(True) is positive
    assert early.current.alternative.predict(False) is not positive
    result = reconsider(original, rows, ticks=ticks, at=cut)
    first, second = result.revisions
    assert result.original is original and original.positive is not positive
    assert (first.parent, first.version, second.parent, second.version) == (1, 2, 2, 3)
    assert first == early.current and first.basis == tuple(rows[:2])
    assert second.finding == "narrowed" and second.alternative == first.alternative
    assert {t.group.origin for t in second.trials} == {r.origin for r in rows[2:]}
    assert {t.finished for t in second.trials} == {True, False} and all(t.matches for t in second.trials)
    assert result == reconsider(original, reversed(rows + rows), ticks=reversed(ticks + ticks), at=cut)
    assert old_choice == demo.prior.learning.decide(**args, outcomes=[r.outcome for r in rows])
    with pytest.raises(FrozenInstanceError):
        first.finding = "narrowed"


@pytest.mark.parametrize("trigger", ["prompt", "cue", None])
def test_free_tick_cannot_reclaim_an_externally_triggered_step(demo, trial, trigger):
    acts, cut = trial
    original, rows, ticks = demo.setup(acts)
    prompted = [Tick(ticks[0].at, trigger), Tick(ticks[0].at + demo.MINUTE, "free")]
    assert not reconsider(original, rows[:2], ticks=prompted, at=cut).revisions
    prompted = [*ticks[:2], Tick(ticks[-1].at, trigger), Tick(ticks[-1].at + demo.MINUTE, "free")]
    assert reconsider(original, rows, ticks=prompted, at=cut).current.finding == "possible_error"
    assert not reconsider(original, rows, ticks=[], at=cut).revisions
    with pytest.raises(ValueError, match="conflicting triggers"):
        reconsider(original, rows, ticks=ticks + prompted, at=cut)


def test_no_inversion_by_default_and_no_forced_choice(demo, trial):
    acts, cut = trial
    for scenario in ("supported", "one_condition", "unknown", "failed"):
        original, rows, ticks = demo.setup(acts, scenario)
        state = reconsider(original, rows, ticks=ticks, at=cut)
        if scenario == "supported":
            assert not state.revisions
        elif scenario == "failed":
            assert state.current.finding == "alternative_failed" and not state.current.trials[-1].matches
            assert state.revisions[0].finding == "possible_error"
        else:
            assert state.current.finding == "possible_error"
            assert (state.current.alternative is None) == (scenario == "unknown")


def test_no_reused_origin_wrong_context_or_hindsight_validation(demo, trial):
    acts, cut = trial
    original, rows, ticks = demo.setup(acts)
    for change in (dict(context="other"), dict(origin=None), dict(topic_finished=None)):
        changed = [*rows[:3], replace(rows[3], **change)]
        assert reconsider(original, changed, ticks=ticks, at=cut).current.finding == "possible_error"
    same = [rows[0], replace(rows[1], origin=rows[0].origin)]
    assert not reconsider(original, same, ticks=ticks, at=cut).revisions
    # A pair already in progress at the instant the rule was proposed cannot validate it.
    late = Tick(acts[2].trace.decision.fact.source.occurred_at, "free")
    report = reconsider(original, rows, ticks=[late, *ticks[1:]], at=cut)
    assert report.current.finding == "possible_error"
    mixed = [rows[0], rows[1], replace(rows[2], origin=rows[1].origin)]
    assert not reconsider(original, mixed, ticks=[ticks[1]], at=cut).revisions


def test_withdrawal_preserves_each_original_version_without_laundering_a_new_basis(demo, trial):
    acts, cut = trial
    original, rows, ticks = demo.setup(acts, "withdrawn")
    before = reconsider(original, rows, ticks=ticks, at=rows[-1].outcome.assessment.known_at)
    after = reconsider(original, rows, ticks=ticks, at=cut)
    assert before.current.finding == "narrowed"
    assert after.superseded and after.current is None and before.revisions == after.revisions
    assert after.revisions[1].basis[-1].outcome.assessment.version == 1
    with pytest.raises(ValueError, match="relabel"):
        reconsider(original, [*rows[:-1], replace(rows[-1], topic_finished=False)], ticks=ticks, at=cut)
    with pytest.raises(ValueError, match="altered"):
        reconsider(original, [replace(rows[0], topic_finished=True), *rows[1:]], ticks=ticks, at=cut)
    with pytest.raises(ValueError):
        replace(rows[1], topic_finished=1)


def test_late_reappraisal_and_revised_original_do_not_create_a_second_forecast(demo, trial):
    acts, cut = trial
    original, rows, ticks = demo.setup(acts)
    late = replace(rows[1], outcome=replace(rows[1].outcome, assessment=replace(
        rows[1].outcome.assessment, known_at=ticks[0].at)))
    assert not reconsider(original, [rows[0], late], ticks=ticks, at=ticks[1].at).revisions
    revised = replace(demo.prior.case(acts[0], 1, version=2, known_at=ticks[-1].at + demo.MINUTE),
                      topic_finished=False)
    history = reconsider(original, [*rows, revised], ticks=ticks, at=cut)
    assert history.original.positive is False and history.superseded and history.current is None
    assert [r.finding for r in history.revisions] == ["possible_error", "narrowed"]
