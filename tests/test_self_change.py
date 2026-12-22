"""A provisional shift needs a separate opportunity that distinguishes the hypotheses."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain.preference_change import Position
from kristina_brain.self_change import at_time
from kristina_brain.self_knowledge import at_time as pooled_at

EXAMPLE = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "self_change.py"))
DEMO, PLAN, EVENT = EXAMPLE["DEMO"], EXAMPLE["PLAN"], EXAMPLE["EVENT"]
day, history, choice = EXAMPLE["day"], EXAMPLE["history"], EXAMPLE["choice"]


@pytest.fixture
async def scene():
    async with DEMO["scenario"]() as sample:
        yield replace(sample, budget=replace(sample.budget, limit=None))


async def read(scene, trials, index=52, plan=PLAN):
    return await at_time(scene.engine, scene.log, event=EVENT, at=day(index), plan=plan, trials=trials,
                         budgets=[scene.budget], marks=scene.marks, signals=[scene.accepted])


async def test_single_inconsistent_choice_and_compatible_followup_are_insufficient(scene):
    result = await read(scene, history("single"))
    assert result.pooled.status == "conflict"
    assert (result.before.accepted, result.before.refused) == (0.5, 0.67)
    assert result.candidate.accepted == 0.8 and result.check.accepted == 0.4
    assert result.limit.direction == "up" and result.limit.verdict == "pending"
    assert result.projected_status is None


async def test_same_frozen_blocks_opposite_outcomes_do_not_rewrite_the_pool(scene):
    up = await read(scene, history("up"))
    challenged = await read(scene, history("exception"))
    assert up.before == challenged.before and up.candidate == challenged.candidate
    assert up.limit.supported and up.projected_status == "ready"
    assert challenged.limit.verdict == "challenged" and challenged.projected_status is None
    assert (up.candidate.accepted, up.candidate.refused) == (0.8, 0.9)
    assert up.pooled.status == challenged.pooled.status == "conflict"
    assert up.before.value == up.candidate.value == 0.75 and up.value.verdict == "compatible"
    assert up.pooled == await pooled_at(scene.engine, scene.log, event=EVENT, at=day(52), trials=history("up"),
                                       budgets=[scene.budget], marks=scene.marks, signals=[scene.accepted])


async def test_symmetric_decline_and_equal_boundary(scene):
    down = await read(scene, history("down"))
    assert down.limit.supported and down.limit.direction == "down"
    assert down.projected_status == "defer"
    assert down.before.value == down.candidate.value
    equal = (*history("single"), choice(34, True, 0.67))
    assert (await read(scene, equal)).limit.supported
    edge = (*EXAMPLE["PREVIOUS"]["history"](), choice(20, False, 0.5, refused_for_cost=True),
            choice(30, False, 0.5, refused_for_cost=True))
    assert (await read(scene, edge)).limit.supported


async def test_value_switch_needs_an_independent_majority_and_no_price_change(scene):
    rows = history("value")
    lower = await read(scene, rows)
    assert (lower.before.value, lower.candidate.value, lower.check.value) == (0.75, 0.25, 0.2)
    assert lower.value.direction == "down" and lower.value.supported
    assert lower.limit.verdict == "compatible" and lower.projected_status is None
    assert (await read(scene, rows[:-1])).value.verdict == "pending"
    opposite = await read(scene, (*rows[:-3], *(choice(i, True, 0) for i in (31, 32, 33))))
    assert opposite.value.verdict == "challenged"
    split = await read(scene, (*rows, *(choice(i, True, 0) for i in (34, 35, 36))))
    assert split.value.verdict == "inconclusive"


def invert(row):
    return choice((row.review.tradeoff.act.event.at - day(0)).days, row.contribution == "rest", 0)


async def test_value_can_increase_under_the_same_rule(scene):
    rows = [invert(r) if r.offer.price == 0 else r for r in history("value")]
    result = await read(scene, rows)
    assert result.value.supported and result.value.direction == "up"
    assert result.limit.verdict == "compatible"


async def test_ambiguous_prices_and_counterexamples_do_not_disappear(scene):
    base = history("up")
    ambiguous = [r for r in base if r.offer.price != 0.75]
    assert (await read(scene, (*ambiguous, choice(34, True, 0.4)))).limit.verdict == "pending"
    contradictory = (*base, choice(35, False, 0.70, refused_for_cost=True))
    result = await read(scene, contradictory)
    assert result.limit.verdict == "conflict" and not result.limit.supported
    within = (*base, choice(25, False, 0.65, refused_for_cost=True))
    # Avoid using the same action as one of the equal-cost controls.
    within = (*[r for r in within[:-1] if r.review.tradeoff.act.event.event_id != "choice-25"], within[-1])
    assert (await read(scene, within)).limit.verdict == "conflict"


async def test_unknown_or_forced_decisions_do_not_validate_a_shift(scene):
    trials = history("single")
    test = choice(30, True, 0.75)
    for change in ({"trigger": "prompt"}, {"trigger": None}, {"comparable": False}, {"capacity": 0.5}):
        excluded = replace(test, offer=replace(test.offer, **change))
        result = await read(scene, (*trials, excluded))
        assert result.limit.verdict == "pending" and not result.limit.revised


async def test_late_knowledge_and_revision_do_not_supply_new_test_events(scene):
    rows = history("up")
    probe = next(r for r in rows if r.offer.price == 0.75)
    old = next(r for r in rows if r.offer.price == 0.8)
    missing = [r for r in rows if r != probe]
    delayed = replace(probe, review=replace(probe.review, known_at=day(44)))
    late = await read(scene, (*missing, delayed))
    assert late.limit.revised and late.limit.verdict == "pending" and not late.limit.supported
    update = replace(old, review=replace(old.review, at=day(51), known_at=day(53), version=2, basis="new-appraisal",
                                         position=Position(None)))
    original = await read(scene, rows)
    assert await read(scene, (*rows, update), 53) == await read(scene, rows, 53)
    revised = await read(scene, (*rows, update), 54)
    assert revised.candidate == original.candidate and revised.limit.verdict == "supported"
    assert revised.limit.revised and not revised.limit.supported and not revised.value.revised
    assert revised.projected_status is None


async def test_a_changed_equal_cost_vote_does_not_retire_an_independent_price_result(scene):
    rows = history("up")
    old = rows[0]
    change = replace(old, review=replace(old.review, version=2, at=day(35), known_at=day(36), basis="new-opinion",
                                         position=Position(None)))
    result = await read(scene, (*rows, change))
    assert result.value.revised and result.limit.supported and result.projected_status == "ready"


async def test_phase_boundaries_owner_and_event_identity(scene):
    rows = history("up")
    assert await read(scene, rows) == await read(scene, reversed(rows * 2))
    later, earlier = await read(scene, rows, 3706), await read(scene, rows, 56)
    assert later.limit == earlier.limit and later.value == earlier.value and later.check == earlier.check
    with pytest.raises(ValueError):
        await read(scene, rows, plan=replace(PLAN, declared=day(11)))
    with pytest.raises(ValueError):
        await read(scene, rows, plan=replace(PLAN, freeze=day(44)))
    with pytest.raises(ValueError):
        await read(scene, rows, plan=replace(PLAN, freeze=rows[-1].offer.quoted_at))
    with pytest.raises(ValueError):
        await read(scene, (*rows, replace(rows[0], offer=replace(rows[0].offer, topic="other"))))
