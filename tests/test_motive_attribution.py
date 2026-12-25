"""Only the observer's exclusive interpretation can change in this private experiment."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from kristina_brain.motive_attribution import review
from kristina_brain.motive_confidence import Encounter
from kristina_brain.self_inquiry import Tick


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import motive_attribution

    return motive_attribution


@pytest.fixture
async def trial(demo):
    return await demo.setup()


@pytest.mark.parametrize("side", ["distance", "contact"])
async def test_both_differences_survive_and_the_original_experience_is_unchanged(demo, side):
    forecast, rows, claim, ticks, cut = await demo.setup(side)
    original = rows[0].outcome.enacted
    decision = original.decision
    before = (decision.fact, decision.intent, decision.experience, decision.public, original.delivery_id)
    result = review(forecast, rows, claim=claim, ticks=ticks, at=cut)
    assert result.status == "qualified"
    change = result.current
    assert change.parent is claim and change.version == 2 and change.parent.version == 1
    assert change.panel.levels == (20, 80)
    assert change.panel.energy_delta == change.panel.repeat_delta == (3, 3)
    assert {r.origin for r in change.panel.cases}.isdisjoint(r.origin for r in change.discovery.basis)
    assert len(change.discovery.basis) == 6 and len(change.panel.cases) == 4
    assert change.discovery.tick.at < change.tick.at
    assert result.target is rows[0] and result.target.encounter.repeated
    assert decision.experience.view.burden == 8 and decision.experience.acceptance is None
    assert decision.experience.view.record.sample.ratings == demo.Ratings(4, 7, 2)
    assert (decision.fact, decision.intent, decision.experience, decision.public, original.delivery_id) == before
    assert not decision.intent.allowed and not (decision.public and decision.public.meaning.commitments)
    assert result == review(forecast, reversed(rows + rows), claim=claim, ticks=reversed(ticks + ticks), at=cut)
    with pytest.raises(FrozenInstanceError):
        change.parent.meaning = "other"


@pytest.mark.parametrize("scenario,status,delta", [
    ("request_only", "unsupported", (0, 0)), ("opposite", "unsupported", (3, -2)),
    ("energy_only", "qualified", (4, 4)), ("missing", "incomplete", None),
    ("open", "no_claim", None), ("prompt", "prompted", (3, 3)),
])
async def test_same_supported_action_forecast_does_not_decide_the_explanation(demo, scenario, status, delta):
    forecast, rows, claim, ticks, cut = await demo.setup(scenario=scenario)
    result = review(forecast, rows, claim=claim, ticks=ticks, at=cut)
    assert result.search.current.phase == "supported" and result.search.current.selected.name == "energy"
    assert result.status == status and (result.current is not None) == (status == "qualified")
    assert (result.panel.energy_delta if result.panel else None) == delta
    if scenario == "request_only":
        assert result.panel.repeat_delta == (5, 5)
    if scenario == "open":
        assert result.original is None and result.revision is None


def test_timing_and_authorship(trial):
    forecast, rows, claim, ticks, cut = trial
    early = review(forecast, rows, claim=claim, ticks=ticks, at=ticks[-2].at)
    assert early.current is None and early.search.current.phase == "supported"
    simultaneous = Tick(rows[-1].outcome.assessment.known_at, "free")
    assert not review(forecast, rows, claim=claim, ticks=[*ticks[:-2], simultaneous], at=cut).revision
    for trigger in ("cue", None, "prompt"):
        clock = [*ticks[:-2], Tick(ticks[-2].at, trigger), ticks[-1]]
        assert review(forecast, rows, claim=claim, ticks=clock, at=cut).status == "prompted"
    with pytest.raises(ValueError, match="observer"):
        replace(claim, author="model")
    for key in (rows[0].outcome.enacted.trace.decision.key, rows[1].outcome.enacted.decision.key,
                claim.key.model_copy(update={"recipient": "someone-else"}),
                claim.key.model_copy(update={"emotional_version": 45})):
        with pytest.raises(ValueError, match="original decision"):
            review(forecast, rows, claim=replace(claim, key=key), ticks=ticks, at=cut)
    with pytest.raises(ValueError, match="prior"):
        review(forecast, rows, claim=replace(claim, at=forecast.at), ticks=ticks, at=cut)


def test_matching_is_strict_and_an_old_episode_cannot_validate_its_own_rule(trial):
    forecast, rows, claim, ticks, cut = trial
    last = rows[-1]
    for edit in (dict(energy=79), dict(repeated=False), dict(repeated=None), dict(origin=rows[6].origin),
                 dict(origin=rows[4].origin), dict(context="other"), dict(encounter=None)):
        if "energy" in edit:
            edit = dict(measurements=(("energy", edit["energy"]),))
        if "repeated" in edit:
            edit = dict(encounter=replace(last.encounter, **edit))
        changed = [*rows[:-1], replace(last, **edit)]
        assert review(forecast, changed, claim=claim, ticks=ticks, at=cut).current is None
    late = Tick(rows[6].outcome.enacted.trace.decision.fact.source.occurred_at, "free")
    result = review(forecast, rows, claim=claim, ticks=[*ticks[:4], late, *ticks[5:]], at=cut)
    assert result.search.current.phase == "supported" and result.panel is None


def test_measurement_must_precede_input_and_be_verified_during_discovery(demo, trial):
    forecast, rows, claim, ticks, cut = trial
    row = rows[2]
    received = row.outcome.enacted.decision.fact.source.occurred_at
    with pytest.raises(ValueError, match="before"):
        replace(row, encounter=Encounter(received, False))
    with pytest.raises(ValueError, match="request"):
        Encounter(received - demo.MINUTE, 1)
    unverified = [*rows[:2], replace(row, encounter=None), *rows[3:]]
    result = review(forecast, unverified, claim=claim, ticks=ticks, at=cut)
    assert result.search.current.phase == "supported" and not result.revision
    revised = replace(row, outcome=demo.prior.learning.evaluate(row.outcome.enacted, None, version=2),
                      encounter=replace(row.encounter, repeated=True))
    with pytest.raises(ValueError, match="relabel"):
        review(forecast, [*rows, revised], claim=claim, ticks=ticks, at=cut)


async def test_withdrawing_the_basis_suspends_the_revision_without_erasing_it(demo):
    forecast, rows, claim, ticks, cut = await demo.setup(scenario="withdrawn")
    before = review(forecast, rows, claim=claim, ticks=ticks, at=rows[-1].outcome.assessment.known_at)
    after = review(forecast, rows, claim=claim, ticks=ticks, at=cut)
    assert before.current and after.status == "superseded" and after.current is None
    assert after.revision == before.revision and after.original == before.original
    assert after.target == before.target and after.target.outcome.enacted.decision.experience.view.burden == 8
