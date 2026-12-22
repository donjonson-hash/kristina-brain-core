"""Causal separation of retrospective preference, acceptance and prospective trust."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest
import pytest_asyncio

from kristina_brain.preference_change import Position as Preference
from kristina_brain.self_regard import capture
from kristina_brain.self_standards import Position

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "self_regard.py"))
day, review = DEMO["day"], DEMO["review"]


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def snapshots():
    async with DEMO["scenario"]() as scene:
        saved = await scene.engine.memory_source("life", source_id="feedback")
        state = await scene.engine.store.load_fast_state("life")
        first, later = await scene.snapshot(71), await scene.snapshot(76)
        assert await scene.engine.memory_source("life", source_id="feedback") == saved
        assert await scene.engine.store.load_fast_state("life") == state
        return first, later


def judgments(snapshot, prefer):
    return tuple(review(f.fact, prefer_actual=prefer) for f in snapshot.choices)


def test_later_owner_preference_alone_changes_grounds_for_respect(snapshots):
    first, _ = snapshots
    approve, regret, missing = first.evaluate(judgments(first, True)), first.evaluate(judgments(first, False)), first.evaluate()
    assert (approve.respect, regret.respect, missing.respect) == (0.5, -0.5, None)
    assert all(item.acceptance is True and item.trust == 0.25 for item in (approve, regret, missing))
    assert approve.endorsed == regret.reconsidered == first.record.farther


def test_next_act_can_restore_some_trust_while_self_appraisal_is_still_negative(snapshots):
    first, later = snapshots
    reviews = (*judgments(first, False), review(later.choices[-1].fact, prefer_actual=True))
    after = later.evaluate(reviews)
    assert after.respect == pytest.approx(-0.2) and after.trust == pytest.approx(0.4)
    assert after.acceptance is None and later.standards.current is None
    assert later.standards.positions == first.standards.positions
    assert later.standards.positions[0].value is True
    assert first.evaluate(reviews) == first.evaluate(reviews[:-1])


def test_each_prediction_precedes_its_own_evidence(snapshots):
    first, later = snapshots
    a, b, c = later.predictions
    assert (a, b) == first.predictions
    assert a.prior.estimate is None and b.prior.estimate == pytest.approx(1 / 3)
    assert c.prior == first.record and c.prior.estimate == 0.25
    for p in later.predictions:
        assert p.event not in (*p.prior.closer, *p.prior.farther)


def test_one_vote_per_act_and_versioned_reconsideration(snapshots):
    first, _ = snapshots
    a, b = judgments(first, False)
    changed = replace(a, version=2, basis="rethink", at=day(67), known_at=day(68),
                      position=Preference(frozenset({a.case.act.aim})))
    current = first.evaluate([changed, a, b, a, changed])
    assert current == first.evaluate([a, b, changed])
    assert current.respect == 0 and current.trust == 0.25 and current.acceptance is True
    assert [r.comparison for r in current.readings] == [a, b, changed]
    assert current.endorsed == (a.key,) and current.reconsidered == (b.key,)
    waiting = first.evaluate([a, replace(changed, known_at=day(70))])
    assert waiting.respect is None and waiting.readings[0].comparison == a
    assert first.evaluate([a, replace(changed, known_at=day(71))]) == first.evaluate([a])


def test_mixed_or_unknown_position_is_not_a_negative_or_a_neutral_vote(snapshots):
    first, _ = snapshots
    a, b = judgments(first, True)
    report = first.evaluate([replace(a, position=Preference(None)),
                             replace(b, position=Preference(frozenset({b.case.act.aim, b.case.alternative})))])
    assert report.respect is None and report.trust == 0.25 and not report.endorsed and not report.reconsidered


def test_external_approval_or_rewritten_act_cannot_be_substituted(snapshots):
    first, _ = snapshots
    a, _ = judgments(first, True)
    with pytest.raises(ValueError):
        replace(a, author="creator")
    counterfeit = replace(a.case, act=replace(a.case.act, observer="creator"))
    for case in (counterfeit, replace(a.case, context="other"), replace(a.case, actual=a.case.other),
                 replace(a.case, act=replace(a.case.act, recipient="other"))):
        with pytest.raises(ValueError):
            first.evaluate([replace(a, case=case, author=case.act.observer)])
    with pytest.raises(ValueError):
        first.evaluate(first.standards.positions)


def test_review_requires_confirmation_independent_grounds_and_contiguous_versions(snapshots):
    first, _ = snapshots
    a, b = judgments(first, True)
    for invalid in ([replace(a, at=first.choices[0].fact.known_at)], [replace(a, version=2)],
                    [a, replace(a, basis="same-version")], [a, replace(b, basis=a.basis)],
                    [a, replace(a, version=2, basis="v2")], [replace(a, basis=first.standards.positions[0].basis)],
                    [replace(a, basis=first.standards.current.forecast.basis)], [replace(a, basis=b.key)]):
        with pytest.raises(ValueError):
            first.evaluate(invalid)


async def test_acceptance_is_separate_from_conduct_and_the_emotional_incident():
    async with DEMO["scenario"]() as scene:
        async def read(*positions, context="manuscript"):
            return await capture(scene.engine, scene.source, at=day(71), context=context, outlook_basis=scene.key,
                                 forecasts=(scene.forecast,), positions=positions)

        unknown = await read()
        assert scene.source.history.signals[0].value is True
        assert unknown.evaluate().acceptance is None
        negative = await read(replace(scene.acceptance, value=False))
        rows = judgments(negative, True)
        assert negative.evaluate(rows).acceptance is False and negative.evaluate(rows).respect == 0.5
        assert negative.evaluate(rows).trust == unknown.evaluate().trust == 0.25
        other = await read(scene.acceptance, context="other")
        assert not other.choices and other.evaluate().trust is None and other.evaluate().acceptance is None
        with pytest.raises(ValueError):
            other.evaluate(rows)


async def test_withdrawal_blocks_forward_use_but_keeps_prior_behavior():
    async with DEMO["scenario"]() as scene:
        stop = Position(scene.acceptance.target, scene.acceptance.author, "pursuit", False,
                        "withdraw", 1, day(68), day(68))
        snap = await capture(scene.engine, scene.source, at=day(71), context="manuscript", outlook_basis=scene.key,
                             forecasts=(scene.forecast,), positions=(scene.acceptance, stop))
        assert snap.record.estimate == 0.25 and snap.evaluate().trust is None
        assert snap.evaluate().acceptance is True


async def test_unnoticed_gaps_count_for_trust_and_a_prompt_is_not_a_free_assessment():
    async with DEMO["PREVIOUS"]["scenario"]() as (engine, data, key):
        clock = tuple(replace(t, trigger="prompt") if t.at in (day(60), day(64)) else t for t in data.ticks)
        snap = await capture(engine, replace(data, ticks=clock), at=day(71), context="manuscript", outlook_basis=key)
        assert snap.standards.question is None and not any(f.notice for f in snap.choices)
        result = snap.evaluate(judgments(snap, True))
        assert result.trust == 0.25 and result.respect is None and not result.readings


async def test_late_confirmation_is_excluded_from_the_earlier_forecast():
    async with DEMO["PREVIOUS"]["scenario"]() as (engine, data, key):
        a, b = data.observations
        late = replace(a, known_at=data.prospects[1].scene.at)
        updated = replace(data, observations=(b, late, b), prospects=data.prospects[::-1] * 2)
        snap = await capture(engine, updated, at=day(71), context="manuscript", outlook_basis=key)
        assert snap.predictions[1].prior.estimate is None
        assert len(snap.record.farther) == 2 and snap.evaluate().trust == 0.25


async def test_ties_constraints_and_missing_confirmation_do_not_become_failures():
    async with DEMO["PREVIOUS"]["scenario"]() as (engine, data, key):
        first, second = data.prospects
        a, b = data.observations
        tied = replace(first, second=replace(first.second, levels=first.first.levels))
        forced = replace(b, case=replace(b.case, free=False))
        third = DEMO["DEMO"]["opportunity"](data.outlooks[0], 68)
        updated = replace(data, prospects=(tied, second, third), observations=(a, forced))
        snap = await capture(engine, updated, at=day(71), context="manuscript", outlook_basis=key)
        assert [f.result for f in snap.choices] == ["tie", "constrained", "pending"]
        result = snap.evaluate([review(a, prefer_actual=True), review(forced, prefer_actual=True)])
        assert result.trust is None and result.endorsed == (first.scene.event,)
        assert result.respect == pytest.approx(1 / 3)
