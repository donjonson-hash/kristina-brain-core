"""Identification, temporal isolation and controlled comparisons for stage 12."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain.preference_change import Position
from kristina_brain.self_knowledge import at_time

EXAMPLE = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "self_knowledge.py"))
DEMO, day, choice = EXAMPLE["DEMO"], EXAMPLE["day"], EXAMPLE["choice"]
TRIALS = EXAMPLE["history"]()


@pytest.fixture
async def scene():
    async with DEMO["scenario"]() as sample:
        yield replace(sample, budget=replace(sample.budget, limit=None))


async def read(scene, trials=TRIALS, index=52, **changes):
    options = dict(at=day(index), event=DEMO["EVENT"], budgets=[scene.budget],
                   marks=scene.marks, signals=[scene.accepted])
    options.update(changes)
    return await at_time(scene.engine, scene.log, trials=trials, **options)


async def test_a_learned_interval_can_change_the_previous_point_decision(scene):
    saved = await scene.engine.memory_source("life", source_id="feedback")
    early, lighter, heavy, far = [await read(scene, index=i) for i in (52, 54, 56, 3706)]
    assert [r.status for r in (early, lighter, heavy, far)] == ["unknown", "ready", "defer", "defer"]
    assert [r.costs[0] for r in (early, lighter, heavy)] == pytest.approx([0.65, 0.45, 0.675])
    for sample in (early, lighter, heavy, far):
        assert sample.estimate == early.estimate
        assert sample.source.experience.acceptance == scene.accepted
        assert sample.source.finding.current == "disagreement"
    assert (early.estimate.value, early.estimate.accepted, early.estimate.refused) == (0.75, 0.5, 0.67)
    assert await scene.engine.memory_source("life", source_id="feedback") == saved
    with pytest.raises(ValueError):
        await read(scene, budgets=[replace(scene.budget, limit=0.6)])


async def test_matched_preferences_and_price_constraints_do_not_vote_for_each_other(scene):
    matched = await read(scene, TRIALS[:6])
    assert matched.estimate.value == 0.75
    assert matched.estimate.accepted is matched.estimate.refused is None
    assert matched.status == "unknown"
    priced = await read(scene, TRIALS[6:], index=54)
    assert priced.estimate.value is None and priced.status == "ready"
    low = tuple(choice(i, i == 14, 0) for i in range(10, 16))
    result = await read(scene, (*low, *TRIALS[6:]), index=54)
    assert result.estimate.value == 0.25 and result.status == priced.status
    assert (await read(scene, ())).estimate.value is None


async def test_no_price_evidence_from_exhaustion_compulsion_cues_or_ambiguous_judgments(scene):
    refused = TRIALS[-1]
    pair = refused.review.tradeoff
    invalid = [replace(refused, offer=replace(refused.offer, **change)) for change in (
        {"capacity": 0.3}, {"capacity": None}, {"comparable": False}, {"comparable": None},
        {"trigger": "prompt"}, {"trigger": "cue"}, {"trigger": None})]
    invalid.extend([replace(refused, refused_for_cost=None), replace(refused, refused_for_cost=False),
                    replace(refused, review=replace(refused.review, tradeoff=replace(pair, free_choice=False))),
                    replace(refused, review=replace(refused.review, position=Position(None))),
                    replace(refused, review=replace(refused.review, position=Position(frozenset({"consider"}))))])
    for excluded in invalid:
        result = await read(scene, [excluded], index=56)
        assert result.estimate.evidence[0].contribution == "excluded"
        assert result.estimate.refused is None and result.status == "unknown"


async def test_boundaries_are_inclusive_for_accepted_and_strict_for_refused(scene):
    for cost, expected in ((0.50, "ready"), (0.51, "unknown"), (0.67, "defer")):
        result = await read(scene, budgets=[replace(scene.budget, effort=cost, sensitivity=0.0)])
        assert result.status == expected
    assert (await read(scene, index=54, budgets=[replace(scene.budget, capacity=0.4)])).status == "defer"
    assert (await read(scene, marks=[])).status == "unknown"
    assert (await read(scene, marks=[], budgets=[replace(scene.budget, sensitivity=0.1)])).status == "ready"


async def test_a_ceiling_at_one_is_distinct_from_no_ceiling(scene):
    limits = [replace(scene.budget, capacity=1, effort=1, sensitivity=0)]
    yes = replace(choice(20, True, 1), offer=replace(TRIALS[-1].offer, price=1, capacity=1))
    no = replace(choice(20, False, 1, refused_for_cost=True), offer=yes.offer)
    assert (await read(scene, (yes,), budgets=limits)).status == "ready"
    assert (await read(scene, (no,), budgets=limits)).status == "defer"
    assert (await read(scene, (), budgets=limits)).status == "unknown"


async def test_conflict_survives_repetition_until_an_explicit_new_version(scene):
    refusal = choice(20, False, 0.5, refused_for_cost=True)
    log = (*TRIALS, refusal)
    conflicting = await read(scene, log)
    assert conflicting.estimate.conflict and conflicting.status == "conflict"
    assert await read(scene, reversed(log * 3)) == conflicting
    withdrawal = replace(refusal, review=replace(refusal.review, version=2, basis="withdrawal",
                                                at=day(52), known_at=day(54), position=Position(None)))
    revised = (*log, withdrawal)
    assert (await read(scene, revised, index=54)).status == "conflict"
    later = await read(scene, revised, at=day(54) + timedelta(seconds=1))
    assert later.estimate.refused == 0.67 and later.status == "ready"
    assert len(later.estimate.evidence) == len(log)


async def test_an_endorsed_alternative_is_not_an_actually_paid_price(scene):
    row = TRIALS[-2]
    revision = replace(row, review=replace(row.review, version=2, basis="reconsidered", at=day(30),
                                          known_at=day(31), position=Position(frozenset({"pause"}))))
    changed = await read(scene, (*TRIALS, revision), index=54)
    assert changed.estimate.accepted == 0.4 and changed.status == "unknown"
    assert changed.estimate.value == 0.75
    with pytest.raises(ValueError):
        await read(scene, (*TRIALS, replace(revision, offer=replace(row.offer, price=0.8))))


async def test_scope_provenance_target_and_historical_cut_are_enforced(scene):
    row = TRIALS[0]
    pair = row.review.tradeoff
    for altered in (replace(pair.act, recipient="other"), replace(pair.act, synthetic=False),
                    replace(pair.act, event=replace(pair.act.event, scope="elsewhere")),
                    replace(pair.act, event=replace(pair.act.event, event_id="event-45"))):
        foreign = replace(row, review=replace(row.review, tradeoff=replace(pair, act=altered)))
        with pytest.raises(ValueError):
            await read(scene, [foreign])
    for trial in (replace(row, offer=replace(row.offer, topic="other")), choice(44, True, 0.3),
                  replace(row, review=replace(row.review, basis="note-45"))):
        with pytest.raises(ValueError):
            await read(scene, [trial])
    with pytest.raises(ValueError):
        replace(row, offer=replace(row.offer, quoted_at=pair.act.event.at))
    hidden = replace(row, review=replace(row.review, basis="note-45", known_at=day(52)))
    assert await read(scene, (*TRIALS, hidden)) == await read(scene)


async def test_cannot_learn_from_own_readiness_or_an_obsolete_question(scene):
    with pytest.raises((TypeError, ValueError)):
        await read(scene, [await read(scene)])
    old = scene.log.history[-1]
    revision = replace(old, basis="correction", version=2, at=day(52), known_at=day(52), position=Position(None))
    changed = replace(scene, log=replace(scene.log, history=(*scene.log.history, revision)))
    result = await read(changed, index=54)
    assert result.status == "superseded" and result.estimate is None
