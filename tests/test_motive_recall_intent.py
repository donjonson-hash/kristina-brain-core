"""Counterfactuals for the private decision to seek contrary memories."""

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from kristina_brain.motive_recall_intent import form
from kristina_brain.motive_selectivity import examine
from kristina_brain.self_inquiry import Tick


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_recall_intent

    return motive_recall_intent


@pytest.fixture
async def trial(demo):
    return demo.inputs(await demo.motive_attribution.setup(), "wary")


@pytest.mark.parametrize("side", ["distance", "contact"])
async def test_same_history_reverses_private_direction_without_touching_public_choice(demo, side):
    base = await demo.motive_attribution.setup(side)
    wary, warm = [demo.inputs(base, s) for s in ("wary", "warm")]
    a, b = [form(**args).current for args in (wary, warm)]
    assert a.estimate.target.history == b.estimate.target.history
    assert a.estimate.target.prior == b.estimate.target.prior
    assert a.outcome == b.outcome == "seek"
    assert (a.seek_tone, b.seek_tone) == (1, -1)
    assert a.score == pytest.approx(0.36) and a.alternative == pytest.approx(1 / 3)
    original = a.estimate.target.prior.prior.attribution.target.outcome.enacted.decision
    assert not original.intent.allowed and original.experience.acceptance is None
    if side == "distance":
        assert original.intent.choice == "pause" and original.public is None
    else:
        assert original.public.meaning.content == {"farewell"} and not original.public.meaning.commitments


async def test_same_sample_personal_priorities_and_cost_can_each_change_the_choice(demo):
    base = await demo.motive_attribution.setup()
    ordinary, rest = [demo.inputs(base, scenario) for scenario in ("wary", "rest")]
    a, b = form(**ordinary).current, form(**rest).current
    assert a.estimate.target.emotional == b.estimate.target.emotional
    assert a.estimate.cost == b.estimate.cost
    assert a.inclined and b.inclined is False and b.outcome == "set_aside" and b.seek_tone is None
    costly = form(**dict(ordinary, estimate=replace(a.estimate, cost=0.1))).current
    assert costly.outcome == "set_aside" and costly.estimate.cost < costly.estimate.limit
    tie = form(**demo.inputs(base, "tie")).current
    assert tie.outcome == "tie" and tie.inclined is None and tie.seek_tone is None


def test_inclination_survives_resource_shortfall_and_personal_boundary(trial):
    e = trial["estimate"]
    for change, outcome in ((dict(limit=0.02), "defer"), (dict(capacity=0.02), "blocked"),
                            (dict(limit=None), "incomplete"), (dict(capacity=None), "incomplete")):
        result = form(**dict(trial, estimate=replace(e, **change))).current
        assert result.outcome == outcome and result.inclined and result.seek_tone is None
    exact = replace(e, capacity=e.cost, limit=e.cost)
    assert form(**dict(trial, estimate=exact)).current.seek_tone == 1
    for change in (dict(chance=None), dict(cost=None)):
        r = form(**dict(trial, estimate=replace(e, **change))).current
        assert r.inclined is None and r.seek_tone is None and r.outcome == "incomplete"


async def test_neutral_omissions_and_improved_recall_do_not_justify_a_contrary_search(demo):
    base = await demo.motive_attribution.setup()
    neutral = demo.inputs(base, "neutral_gap")
    assert neutral["estimate"].target.doubt
    assert form(**neutral).status == "no_contrast"
    assert form(**demo.inputs(base, "recent")).status == "no_doubt"
    missing = demo.inputs(base, "wary")
    missing["preferences"] = demo.motive_fairness.inputs(base, "missing")["preferences"]
    e = missing.pop("estimate")
    r = form(**missing, estimate=replace(e, target=examine(**missing).current)).current
    assert r.outcome == "incomplete" and r.seek_tone is None


def test_first_opportunity_and_information_cut_are_strict(trial):
    *earlier, tick = trial["ticks"]
    assert form(**dict(trial, at=tick.at)).status == "pending"
    for trigger in ("prompt", "cue", None):
        clock = [*earlier, Tick(tick.at, trigger), Tick(tick.at + timedelta(minutes=1), "free")]
        result = form(**dict(trial, ticks=clock))
        assert result.status == ("unknown_trigger" if trigger is None else "prompted")
        assert result.historical is None
    e = trial["estimate"]
    for item in (None, replace(e, known_at=tick.at)):
        assert form(**dict(trial, estimate=item)).status == "incomplete"
    repeated = {k: reversed(v + v) if k in ("ticks", "rows", "impressions", "preferences") else v
                for k, v in trial.items()}
    assert form(**repeated) == form(**trial)


def test_rejects_borrowed_estimates_and_reused_evidence(trial):
    e = trial["estimate"]
    for patch in (dict(author="alex"), dict(at=e.target.tick.at), dict(chance=True), dict(cost=float("nan"))):
        with pytest.raises(ValueError):
            replace(e, **patch)
    for basis in (e.target.history[0].basis, e.target.state.episode.event_id, trial["claim"].basis,
                  trial["standard"].basis, trial["preferences"][0].basis):
        with pytest.raises(ValueError, match="reused"):
            form(**dict(trial, estimate=replace(e, basis=basis)))
    with pytest.raises(ValueError, match="another audit"):
        form(**dict(trial, limit=3))


async def test_withdrawal_before_and_after_formation(demo, trial):
    base = await demo.motive_attribution.setup(scenario="withdrawn")
    withdrawn = base[1][-1]
    tick = trial["ticks"][-1]
    original = form(**trial).current
    for seconds in (-1, 1):
        moment = tick.at + timedelta(seconds=seconds)
        record = replace(withdrawn, outcome=replace(withdrawn.outcome,
                                                   assessment=replace(withdrawn.outcome.assessment, known_at=moment)))
        result = form(**dict(trial, rows=[*trial["rows"], record]))
        assert result.current is None
        if seconds < 0:
            assert result.status == "no_basis" and result.historical is None
        else:
            assert result.status == "superseded" and result.historical == original
