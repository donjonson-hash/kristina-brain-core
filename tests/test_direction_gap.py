"""The same choice can have different meanings. A later review cannot change the fact."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain.direction_gap import replay

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "direction_gap.py"))
day, CLOCK = DEMO["day"], DEMO["CLOCK"]
forecast, opportunity, choose = DEMO["PREVIOUS"]["forecast"], DEMO["opportunity"], DEMO["choose"]


@pytest.fixture
async def sample():
    async with DEMO["PREVIOUS"]["scenario"]() as scene:
        row = forecast(scene.target)
        plan = opportunity(row)
        yield scene, row, plan, choose(plan.scene, 58, deadline=True)


async def read(sample, *, ticks=CLOCK, index=65, rows=None, plans=None, facts=None):
    scene, row, plan, fact = sample
    return await replay(scene.engine, scene.history, ticks=ticks, at=day(index),
                        preferences=scene.preferences, comparisons=(scene.target.comparison,),
                        outlooks=(row,) if rows is None else rows, prospects=(plan,) if plans is None else plans,
                        observations=(fact,) if facts is None else facts)


async def test_two_opposite_choices_under_one_unchanged_intention(sample):
    scene, row, first, work = sample
    saved = await scene.engine.memory_source("life", source_id="feedback")
    state = await scene.engine.store.load_fast_state("life")
    second = opportunity(row, 61)
    rest = choose(second.scene, 62, deadline=False)
    result = await read(sample, plans=[second, first, second], facts=[rest, work, work], ticks=reversed(CLOCK * 2))
    one, two = result.findings
    assert one.formation == two.formation == result.directions.current[0]
    assert one.formation.intention.direction == "combine"
    assert (one.fact, two.fact) == (work, rest)
    assert [one.result, two.result] == ["farther", "closer"]
    assert [one.chosen_loss, two.chosen_loss] == pytest.approx([0.4, 0.1])
    assert [one.gap, two.gap] == pytest.approx([0.3, -0.3])
    assert one.notice == CLOCK[-2] and two.notice is None
    assert await scene.engine.memory_source("life", source_id="feedback") == saved
    assert await scene.engine.store.load_fast_state("life") == state


async def test_intention_rather_than_best_imaginable_combination_is_the_reference(sample):
    scene, _, _, fact = sample
    keep = forecast(scene.target, (0.9, 0.1, 0.1))
    finding, = (await read(sample, rows=[keep])).findings
    assert finding.fact == fact and finding.formation.intention.profile != finding.formation.ideal
    assert finding.result == "closer" and finding.chosen_loss == 0
    assert finding.gap == pytest.approx(-0.1)


async def test_imagining_a_profile_without_selecting_it_cannot_produce_a_gap(sample):
    _, row, _, _ = sample
    finding, = (await read(sample, rows=[replace(row, capacity=0.01)])).findings
    assert finding.formation.ideal and finding.formation.intention is None
    assert finding.result == "no_intention" and finding.gap is None and finding.notice is None


async def test_act_confirmation_and_free_notice_have_separate_exclusive_cuts(sample):
    _, _, _, fact = sample
    pending, = (await read(sample, index=59)).findings
    assert pending.result == "pending" and pending.fact is None and pending.gap is None
    measured, = (await read(sample, index=60)).findings
    assert measured.fact == fact and measured.result == "farther" and measured.notice is None
    later = replace(fact, known_at=day(60))
    assert (await read(sample, facts=[later])).findings[0].notice == CLOCK[-1]


@pytest.mark.parametrize("trigger", ["cue", "prompt", None])
async def test_prompted_first_review_cannot_be_reclaimed_by_waiting(sample, trigger):
    clock = (*CLOCK[:-2], replace(CLOCK[-2], trigger=trigger), CLOCK[-1])
    finding, = (await read(sample, ticks=clock)).findings
    assert finding.result == "farther" and finding.notice is None


async def test_missing_freedom_or_unaffordable_alternative_is_not_a_discrepancy(sample):
    _, _, plan, fact = sample
    for free, expected in [(False, "constrained"), (None, "unknown")]:
        receipt = replace(fact, case=replace(fact.case, free=free))
        item, = (await read(sample, facts=[receipt])).findings
        assert item.result == expected and item.gap is None and item.notice is None
    for limit, expected in [(0.15, "over_limit"), (None, "unknown"), (0.2, "farther")]:
        item, = (await read(sample, plans=[replace(plan, limit=limit)])).findings
        assert item.result == expected and (item.gap is None) == (expected != "farther")


async def test_surplus_cannot_compensate_a_shortfall_or_be_penalized(sample):
    plan = sample[2]
    high = replace(plan.first, levels=(("clarity", 1.0), ("rest", 0.7)))
    exact = replace(plan.second, levels=(("clarity", 0.8), ("rest", 0.8)))
    item, = (await read(sample, plans=[replace(plan, first=high, second=exact)])).findings
    assert item.result == "farther" and item.gap == pytest.approx(0.1 * 2 / 3)
    above = replace(high, levels=(("clarity", 1), ("rest", 0.9)))
    tie, = (await read(sample, plans=[replace(plan, first=above, second=exact)])).findings
    assert tie.result == "tie" and tie.gap == 0 and tie.notice is None


async def test_partial_projection_never_scores_as_zero(sample):
    plan = sample[2]
    for second in (replace(plan.second, cost=None), replace(plan.second, levels=(("clarity", None), ("rest", 0.8)))):
        finding, = (await read(sample, plans=[replace(plan, second=second)])).findings
        assert finding.result == "unknown" and finding.gap is None and finding.notice is None


async def test_revision_before_act_blocks_scoring_after_act_preserves_history(sample):
    _, row, _, fact = sample
    change = day(57) + timedelta(hours=1)
    earlier = replace(row, version=2, at=change, known_at=change, basis="new-cost", limit=0.01)
    later = replace(earlier, known_at=day(58) + timedelta(hours=1))
    invalidated = await read(sample, rows=(earlier, row))
    finding, = invalidated.findings
    assert finding.result == "superseded" and finding.gap is None and finding.fact == fact
    preserved = await read(sample, rows=(later, row))
    assert preserved.findings[0].result == "farther"
    assert preserved.directions.current[0].intention is None
    assert preserved.directions.history[0] == preserved.findings[0].formation


async def test_no_retroactive_forecasts_or_unbound_observations(sample):
    _, _, plan, fact = sample
    for plans in ([], [replace(plan, known_at=fact.case.act.event.at)], [plan, replace(plan, limit=0.1)],
                  [replace(plan, scene=replace(plan.scene, at=day(56)))], [replace(plan, outlook_basis="absent")]):
        with pytest.raises(ValueError):
            await read(sample, plans=plans)
    with pytest.raises(ValueError):
        await read(sample, facts=[fact, choose(plan.scene, 58, deadline=False)])


async def test_rejects_swapped_evidence_identity_or_goals(sample):
    scene, row, plan, _ = sample
    changed = replace(plan.first, levels=(("rest", 1), ("other", 1)))
    for forged in (replace(plan, basis=row.basis), replace(plan, basis=scene.preferences[0].basis),
                   replace(plan, first=changed), replace(plan, scene=replace(plan.scene, recipient="other")),
                   replace(plan, scene=replace(plan.scene, study=replace(plan.scene.study, synthetic=False)))):
        with pytest.raises(ValueError):
            await read(sample, plans=[forged], facts=[])
    with pytest.raises(ValueError):
        replace(plan, first=plan.second, second=plan.first)
    with pytest.raises(ValueError):
        replace(plan.first, levels=(("rest", float("nan")),))


async def test_confirmation_must_match_both_previously_recorded_options(sample):
    _, _, plan, receipt = sample
    case = receipt.case
    for forged in (replace(case, actual=case.other), replace(case, other=()), replace(case, context="other"),
                   replace(case, act=replace(case.act, recipient="other")),
                   replace(case, act=replace(case.act, observer="other"))):
        with pytest.raises(ValueError):
            await read(sample, facts=[replace(receipt, case=forged)])
    swapped = replace(plan, scene=replace(plan.scene, first=plan.scene.second, second=plan.scene.first),
                      first=plan.second, second=plan.first)
    item, = (await read(sample, plans=[swapped])).findings
    assert item.gap == pytest.approx(0.3)
