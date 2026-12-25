"""The first plausible explanation is not entitled to the next decision."""

from dataclasses import replace
from pathlib import Path

import pytest

from kristina_brain.motive_discovery import Rule, discover
from kristina_brain.self_inquiry import Tick


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_discovery

    return motive_discovery


@pytest.fixture
async def trial(demo):
    acts, args = await demo.prior.learning.series("distance", count=6)
    return acts, args["fact"].source.occurred_at


@pytest.mark.parametrize("side", ["distance", "contact"])
@pytest.mark.parametrize("scenario,expected", [
    ("energy", Rule("energy", 100, False)), ("topic", Rule("topic_finished", 1, True)),
    ("meetings", Rule("meetings", 10, True)),
])
async def test_context_changes_the_winner_without_changing_the_appraisals(demo, side, scenario, expected):
    acts, args = await demo.prior.learning.series(side, count=6)
    forecast, rows, ticks = demo.setup(acts, scenario)
    cut = args["fact"].source.occurred_at
    original = demo.prior.learning.decide(**args, outcomes=[r.outcome for r in rows])
    report = discover(forecast, rows, ticks=ticks, at=cut)
    opening, contrast, choice, partial, result = report.revisions
    assert report.original is forecast and forecast.positive is False and report.current == result
    assert len(opening.remaining) == 3 and not opening.selected
    assert len(contrast.remaining) == 2 and not contrast.selected
    assert choice.selected == expected and choice.phase == "selected" and not choice.checks
    assert partial.phase == "selected" and len(partial.checks) == 1
    assert result.phase == "supported" and result.selected == expected
    assert {g.origin for g in result.checks} == {r.origin for r in rows[4:]}
    assert discover(forecast, rows[:4], ticks=ticks, at=ticks[3].at).revisions == report.revisions[:3]
    assert report == discover(forecast, reversed(rows + rows), ticks=reversed(ticks + ticks), at=cut)
    assert original == demo.prior.learning.decide(**args, outcomes=[r.outcome for r in rows])


def test_unanticipated_measurement_and_reversed_scale_are_learned_without_refitting(demo, trial):
    acts, cut = trial
    original, rows, ticks = demo.setup(acts)
    # New vocabulary and an opposite direction. Values 7 and 188 define a non-integral midpoint.
    rows = [replace(r, measurements=(("unseen", v),)) for r, v in zip(rows, (7, 188, 98, 97, 100, 96), strict=True)]
    forecast = demo.prior.freeze(demo.prior.learning.TOPIC, "distance", demo.prior.ROUTINE, rows, at=original.at)
    result = discover(forecast, rows, ticks=ticks, at=cut)
    rule = Rule("unseen", 195, True)
    assert result.current.phase == "supported" and result.current.selected == rule
    assert rule in result.revisions[0].remaining and rule.predict(98) and not rule.predict(97)
    changed = [r if i < 2 else replace(r, measurements=(*r.measurements, ("late", i))) for i, r in enumerate(rows)]
    assert discover(forecast, changed, ticks=ticks, at=cut).current.selected == rule


def test_ties_missing_and_all_refuted_are_distinct(demo, trial):
    acts, cut = trial
    for name, phase in (("tie", "search"), ("missing", "incomplete")):
        forecast, rows, ticks = demo.setup(acts, name)
        current = discover(forecast, rows, ticks=ticks, at=cut).current
        assert current.phase == phase and not current.selected
        assert len(current.remaining) == (3 if name == "tie" else 1)
    forecast, rows, ticks = demo.setup(acts)
    rows[2] = replace(rows[2], measurements=rows[0].measurements)
    current = discover(forecast, rows, ticks=ticks, at=cut).current
    assert current.phase == "rejected" and not current.remaining and not current.selected


@pytest.mark.parametrize("signal", ["prompt", "cue", None])
def test_no_claiming_a_prompted_selection_or_confirmation(demo, trial, signal):
    acts, cut = trial
    forecast, rows, ticks = demo.setup(acts)
    for i, expected in ((0, None), (2, "search"), (4, "selected")):
        asked = [*ticks[:i], Tick(ticks[i].at, signal), Tick(ticks[i].at + demo.MINUTE, "free")]
        current = discover(forecast, rows[:i + 2], ticks=asked, at=cut).current
        assert (current.phase if current else None) == expected


def test_provenance_time_and_context_exclude_false_holdouts(demo, trial):
    acts, cut = trial
    forecast, rows, ticks = demo.setup(acts)
    for change in (dict(origin=None), dict(context="elsewhere"), dict(origin=rows[3].origin)):
        changed = [*rows[:5], replace(rows[5], **change)]
        current = discover(forecast, changed, ticks=ticks, at=cut).current
        assert current is None or current.phase != "supported"
    delayed = Tick(acts[4].trace.decision.fact.source.occurred_at, "free")
    current = discover(forecast, rows, ticks=[*ticks[:2], delayed, *ticks[3:]], at=cut).current
    assert current.phase == "selected" and len(current.checks) == 1
    rows[-1] = replace(rows[-1], measurements=(("energy", 40),))
    rows[-1] = replace(rows[-1], outcome=demo.prior.learning.evaluate(acts[-1], 1))
    assert discover(forecast, rows, ticks=ticks, at=cut).current.phase == "selected"


def test_withdrawal_or_new_counterexample_does_not_promote_the_runner_up(demo, trial):
    acts, cut = trial
    forecast, rows, ticks = demo.setup(acts, "withdrawn")
    old = discover(forecast, rows, ticks=ticks, at=rows[-1].outcome.assessment.known_at)
    after = discover(forecast, rows, ticks=ticks, at=cut)
    assert old.current.phase == "supported" and after.superseded and after.current is None
    assert after.revisions == old.revisions
    with pytest.raises(ValueError, match="relabel"):
        discover(forecast, [*rows[:-1], replace(rows[-1], measurements=())], ticks=ticks, at=cut)
    forecast, rows, ticks = demo.setup(acts, "failed")
    assert discover(forecast, rows, ticks=ticks[:-1], at=cut).superseded
    rejected = discover(forecast, rows, ticks=ticks, at=cut).current
    assert rejected.phase == "rejected" and not rejected.remaining and rejected.selected.name == "energy"


def test_observations_are_locked_and_cannot_be_used_as_a_second_topic_label(demo, trial):
    acts, cut = trial
    forecast, rows, ticks = demo.setup(acts)
    for invalid in ([("x", 1)], (("x", True),), (("x", 1), ("x", 2)), (("topic_finished", 1),)):
        with pytest.raises(ValueError):
            replace(rows[0], measurements=invalid)
    with pytest.raises(ValueError, match="altered"):
        discover(forecast, [replace(rows[0], measurements=()), *rows[1:]], ticks=ticks, at=cut)


async def test_late_report_disqualifies_a_holdout_even_from_another_context(demo):
    acts, args = await demo.prior.learning.series("distance", count=7)
    forecast, rows, ticks = demo.setup((*acts[:2], *acts[3:]))
    late = replace(demo.prior.case(acts[2], 1, known_at=ticks[-1].at + demo.MINUTE),
                   context="another", origin=rows[-1].origin)
    before = discover(forecast, [*rows, late], ticks=ticks, at=late.outcome.assessment.known_at)
    after = discover(forecast, [*rows, late], ticks=ticks, at=args["fact"].source.occurred_at)
    assert before.current.phase == "supported"
    assert after.superseded and after.revisions == before.revisions and after.current is None


def test_mixed_origin_cannot_decide_a_contest_and_equal_threshold_is_high(demo, trial):
    acts, cut = trial
    forecast, rows, ticks = demo.setup(acts)
    rows[3] = replace(rows[3], origin=rows[2].origin)
    report = discover(forecast, rows, ticks=[ticks[0], *ticks[2:]], at=cut)
    assert report.current.phase == "incomplete" and report.current.selected is None
    assert len(report.current.remaining) == 3
    forecast, rows, ticks = demo.setup(acts)
    rows[-1] = replace(rows[-1], measurements=(("energy", 50),))
    assert discover(forecast, rows, ticks=ticks, at=cut).current.phase == "supported"
