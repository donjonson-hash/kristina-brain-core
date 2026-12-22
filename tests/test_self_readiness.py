"""A budget for reflection cannot create an answer, change a fact or imply consent."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemoryInterpretation
from kristina_brain.preference_change import Position
from kristina_brain.self_readiness import at_time

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "self_readiness.py"))
day, EVENT = DEMO["day"], DEMO["EVENT"]


@pytest.fixture
async def scene():
    async with DEMO["scenario"]() as value:
        yield value


async def read(scene, index=52, **changes):
    kwargs = dict(at=day(index), event=EVENT, marks=scene.marks, budgets=[scene.budget], signals=[scene.accepted])
    kwargs.update(changes)
    return await at_time(scene.engine, scene.log, **kwargs)


async def test_readiness_can_reverse_twice_without_reversing_acceptance_or_changing_memory(scene):
    engine = scene.engine
    before = await engine.memory_source("life", source_id="feedback")
    fast = await engine.store.load_fast_state("life")
    early, middle, late, far = [await read(scene, i) for i in (52, 54, 56, 3706)]
    assert [r.status for r in (early, middle, late)] == ["defer", "ready", "defer"]
    assert [r.margin[0] for r in (early, middle, late)] == pytest.approx([-0.05, 0.15, -0.075])
    for result in (early, middle, late, far):
        assert result.finding.current == "disagreement" and result.finding == early.finding
        assert result.experience.acceptance == scene.accepted and result.experience.completion is None
    assert far.status == late.status and far.margin == late.margin
    assert await engine.memory_source("life", source_id="feedback") == before
    assert await engine.store.load_fast_state("life") == fast


async def test_understanding_acceptance_and_completion_are_not_switches(scene):
    for flag in (False, True):
        answers = [replace(scene.accepted, axis=a, value=flag) for a in ("acceptance", "completion", "understanding")]
        assert (await read(scene, signals=answers)).status == "defer"
        assert (await read(scene, 54, signals=answers)).status == "ready"
    silent = await read(scene, 54, signals=[])
    assert silent.status == "ready" and silent.experience.acceptance is None


async def test_doubt_is_a_reading_and_an_open_question_has_no_reading(scene):
    other = DEMO["inputs"](own_gallery=True)
    target = other.find(EVENT, day(51))
    result = await read(replace(scene, log=other, budget=replace(scene.budget, target=target)), 54)
    assert result.status == "ready" and result.finding.current == "doubt"
    unanswered = await read(scene, event="event-50", budgets=[])
    assert unanswered.status == "no_reading" and unanswered.finding.question is not None
    assert unanswered.margin is None


async def test_limit_and_resources_constrain_each_other_and_equality_is_affordable(scene):
    for capacity, limit in [(0.2, 1.0), (1.0, 0.2)]:
        result = await read(scene, 54, budgets=[replace(scene.budget, capacity=capacity, limit=limit)])
        assert result.status == "defer"
    exact = await read(scene, budgets=[replace(scene.budget, limit=0.65)])
    assert exact.margin == pytest.approx((0, 0)) and exact.status == "ready"
    assert (await read(scene, budgets=[replace(scene.budget, sensitivity=0)])).status == "ready"


async def test_hidden_burden_is_an_interval_not_zero_or_the_previous_value(scene):
    hidden = await read(scene, 54, marks=scene.marks[:1])
    assert hidden.experience.view.status == "unrated"
    assert hidden.margin == pytest.approx((-0.15, 0.35)) and hidden.status == "unknown"
    cheap = await read(scene, 54, marks=[], budgets=[replace(scene.budget, sensitivity=0.1)])
    costly = await read(scene, 54, marks=[], budgets=[replace(scene.budget, effort=0.7)])
    assert cheap.status == "ready" and costly.status == "defer"


async def test_withdrawal_never_recovers_an_old_score(scene):
    scene.clock.advance(minutes=1)
    note = MemoryInterpretation(source_id="feedback", source_revision=scene.budget.fact.revision,
                                expected_version=3, zone="emotional", interpretation_id="withdraw", meaning_id=None)
    await scene.engine.interpret_memory("life", interpretation=note)
    result = await read(scene, 56)
    assert result.status == "unknown" and result.experience.view.status == "withdrawn"
    assert result.margin == pytest.approx((-0.15, 0.35))


async def test_versions_are_private_ordered_and_strictly_as_of(scene):
    first = scene.budget
    second = replace(first, basis="reconsider", version=2, at=day(52), known_at=day(53), limit=0.3)
    assert (await read(scene, 51)).status == "unknown"
    assert (await read(scene, 53, budgets=[second, first])).budget == first
    result = await read(scene, 54, budgets=[second, first, first])
    assert result.status == "defer" and result.budget == second
    withdrawn = replace(second, effort=None)
    assert (await read(scene, 54, budgets=[first, withdrawn])).status == "unknown"
    for invalid in ([second], [first, replace(first, limit=0.3)], [first, replace(second, basis=first.basis)],
                    [replace(first, basis="note-45")], [first, replace(second, at=first.known_at)]):
        with pytest.raises(ValueError):
            await read(scene, 54, budgets=invalid)


async def test_cannot_attach_an_estimate_to_a_rewritten_reading_or_another_observation(scene):
    budget = scene.budget
    with pytest.raises(ValueError):
        replace(budget, author="visitor")
    with pytest.raises(ValueError):
        replace(budget, capacity=True)
    with pytest.raises(ValueError):
        replace(budget, at=budget.target.assessment.review.at)
    forged = replace(budget.target, assessment=replace(budget.target.assessment, reading="agreement"))
    with pytest.raises(ValueError):
        await read(scene, budgets=[replace(budget, target=forged)])
    with pytest.raises(ValueError):
        await read(scene, budgets=[replace(budget, fact=replace(budget.fact, revision=budget.fact.revision + 1))])
    with pytest.raises(ValueError):
        await read(scene, marks=[replace(scene.marks[0], topic="gallery")])
    with pytest.raises(ValueError):
        await read(scene, event="event-40")


async def test_new_evidence_can_supersede_the_target_but_does_not_rewrite_prior_readiness(scene):
    old = scene.log.history[-1]
    update = replace(old, basis="revised-trip", version=2, at=day(53), known_at=day(54), position=Position(None))
    enriched = replace(scene, log=replace(scene.log, history=(*scene.log.history, update)))
    assert await read(enriched, 54) == await read(scene, 54)
    stale = await read(enriched, 56)
    assert stale.status == "superseded" and stale.margin is None
    assert stale.finding.assessment == scene.budget.target.assessment
