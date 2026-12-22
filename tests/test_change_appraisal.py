"""Behavioral change, a private comparison and an attitude have separate evidence."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain.change_appraisal import History, replay
from kristina_brain.preference_change import Position
from kristina_brain.self_inquiry import Tick

EXAMPLE = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "change_appraisal.py"))
PREVIOUS, day, CLOCK = EXAMPLE["CONTROL"], EXAMPLE["day"], EXAMPLE["CLOCK"]
priorities, consequences = EXAMPLE["priorities"], EXAMPLE["consequences"]


@pytest.fixture
async def sample():
    async with EXAMPLE["DEMO"]["scenario"]() as scene:
        data = History(scene.log, PREVIOUS["EVENT"], PREVIOUS["PLAN"], (replace(scene.budget, limit=None),),
                       PREVIOUS["history"]("up"), scene.marks, (scene.accepted,))
        initial = await replay(scene.engine, data, ticks=CLOCK, at=day(53))
        notice = initial.reflections[0].notice
        yield scene.engine, data, consequences(notice)


async def read(sample, *, ticks=CLOCK, index=55, comparisons=None, reviews=None, data=None):
    engine, source, row = sample
    return await replay(engine, source if data is None else data, ticks=ticks, at=day(index),
                        comparisons=(row,) if comparisons is None else comparisons,
                        preferences=priorities(3) if reviews is None else reviews)


async def test_change_notice_and_appraisal_use_three_exclusive_cuts(sample):
    change = await read(sample, index=52)
    assert change.study.limit.supported and not change.reflections
    notice = (await read(sample, index=53)).reflections[0]
    assert notice.notice.tick == CLOCK[0] and not notice.history
    assert notice.notice.change.axis == "limit" and notice.notice.change.direction == "up"
    assert [len(b) for b in notice.notice.change.blocks] == [3, 2, 1]
    assert (await read(sample, index=54)).reflections[0].current is None
    assert (await read(sample, index=55)).reflections[0].current.tick == CLOCK[1]


async def test_same_change_and_consequences_opposite_priorities_or_no_evidence(sample):
    saved = await sample[0].memory_source("life", source_id="feedback")
    positive, negative, balanced, unknown = [
        (await read(sample, reviews=priorities(n) if n is not None else ())).reflections[0]
        for n in (3, 1, 2, None)]
    assert all(r.notice == positive.notice for r in (negative, balanced, unknown))
    assert positive.current.comparison == negative.current.comparison
    assert [r.current.score for r in (positive, negative, balanced)] == pytest.approx([0.2, -0.2, 0])
    assert [r.current.attitude for r in (positive, negative, balanced, unknown)] == [
        "approve", "disapprove", "balanced", "unknown"]
    assert unknown.current.score is None
    assert await sample[0].memory_source("life", source_id="feedback") == saved


@pytest.mark.parametrize("trigger", ["prompt", "cue", None])
async def test_a_prompt_cannot_be_reclaimed_by_a_later_free_tick(sample, trigger):
    prompted = (replace(CLOCK[0], trigger=trigger), CLOCK[1])
    assert not (await read(sample, ticks=prompted, comparisons=())).reflections
    with pytest.raises(ValueError):
        await read(sample, ticks=prompted)
    later = (CLOCK[0], replace(CLOCK[1], trigger=trigger), Tick(day(56), "free"))
    reflection, = (await read(sample, ticks=later, index=57)).reflections
    assert reflection.current is None and reflection.history == ()


async def test_unconfirmed_changes_do_not_create_notices_and_both_directions_can_be_disliked(sample):
    engine, data, _ = sample
    for branch in ("single", "exception"):
        source = replace(data, trials=PREVIOUS["history"](branch))
        assert not (await read(sample, data=source, comparisons=())).reflections
    for branch, axis in (("down", "limit"), ("value", "value")):
        source = replace(data, trials=PREVIOUS["history"](branch))
        first = await replay(engine, source, ticks=CLOCK, at=day(53))
        notice = first.reflections[0].notice
        assert notice.change.axis == axis and notice.change.direction == "down"
        result = await read(sample, data=source, comparisons=[consequences(notice)], reviews=priorities(1))
        assert result.reflections[0].current.attitude == "disapprove"


async def test_axis_specific_invalidation_preserves_the_historical_appraisal(sample):
    _, data, row = sample
    event = next(t for t in data.trials if t.offer.price == 0.75)
    revision = replace(event, review=replace(event.review, at=day(55), known_at=day(56), version=2,
                                             basis="withdraw-pricing", position=Position(None)))
    changed = replace(data, trials=(*data.trials, revision))
    before, = (await read(sample, data=changed, index=56)).reflections
    after, = (await read(sample, data=changed, index=57)).reflections
    assert before.current.comparison == row and after.history == before.history
    assert after.current is None and after.superseded
    assert not (await read(sample, data=changed, ticks=[Tick(day(57), "free")],
                           comparisons=[], index=58)).reflections
    other = data.trials[0]
    unrelated = replace(other, review=replace(other.review, at=day(55), known_at=day(56), version=2,
                                              basis="withdraw-value", position=Position(None)))
    intact = replace(data, trials=(*data.trials, unrelated))
    assert (await read(sample, data=intact, index=57)).reflections[0].current == before.current


async def test_reappraisal_is_versioned_and_does_not_change_the_original_notice(sample):
    row = sample[2]
    reverse = tuple(replace(o, before=o.after, after=o.before) for o in row.outcomes)
    later = replace(row, version=2, basis="later", at=day(55), known_at=day(56), outcomes=reverse)
    clock = (*CLOCK, Tick(day(57), "free"))
    old = (await read(sample, comparisons=[row, later], ticks=clock, index=56)).reflections[0]
    waiting = (await read(sample, comparisons=[row, later], ticks=clock, index=57)).reflections[0]
    current = (await read(sample, comparisons=[later, row], ticks=clock, index=58)).reflections[0]
    assert old.notice == waiting.notice == current.notice
    assert old.current.attitude == "approve" and waiting.current is None
    assert current.current.attitude == "disapprove" and current.history[:1] == old.history


async def test_missing_consequences_are_not_a_zero_and_no_version_is_forced_by_time(sample):
    row = sample[2]
    incomplete = replace(row, outcomes=(replace(row.outcomes[0], after=None), row.outcomes[1]))
    current = (await read(sample, comparisons=[incomplete])).reflections[0].current
    assert current.score is None and current.attitude == "unknown"
    far = await read(sample, comparisons=[], index=3706, ticks=(*CLOCK, Tick(day(3705), "free")))
    assert far.reflections[0].history == ()


async def test_shared_evidence_wrong_owner_recipient_and_counterfeit_notice_fail(sample):
    _, data, row = sample
    with pytest.raises(ValueError):
        replace(row, author="other")
    with pytest.raises(ValueError):
        replace(row, at=row.notice.tick.at)
    with pytest.raises(ValueError):
        await read(sample, reviews=[data.trials[0].review])
    with pytest.raises(ValueError):
        await read(sample, comparisons=[replace(row, basis=data.trials[0].review.basis)])
    forged = replace(row.notice, change=replace(row.notice.change, direction="down"))
    with pytest.raises(ValueError):
        await read(sample, comparisons=[replace(row, notice=forged)])
    original = priorities(3)[0]
    for action in (replace(original.tradeoff.act, recipient="other"), replace(original.tradeoff.act, synthetic=False)):
        with pytest.raises(ValueError):
            await read(sample, reviews=[replace(original, tradeoff=replace(original.tradeoff, act=action))])


async def test_order_idempotency_and_version_conflicts(sample):
    row = sample[2]
    original = await read(sample)
    assert await read(sample, ticks=reversed(CLOCK * 2), comparisons=[row, row],
                      reviews=reversed(priorities(3) * 2)) == original
    with pytest.raises(ValueError):
        await read(sample, ticks=(*CLOCK, replace(CLOCK[0], trigger=None)))
    for invalid in ([replace(row, version=2)], [row, replace(row, basis="conflict")]):
        with pytest.raises(ValueError):
            await read(sample, comparisons=invalid)


async def test_revised_priorities_retire_only_the_attitude_until_a_new_comparison(sample):
    row = sample[2]
    initial = priorities(3)
    changed = replace(initial[0], version=2, basis="priority-reconsidered", at=day(55), known_at=day(56),
                      position=Position(frozenset({"break"})))
    reviews = (*initial, changed)
    before = (await read(sample, index=56, reviews=reviews)).reflections[0]
    after = (await read(sample, index=57, reviews=reviews)).reflections[0]
    assert before.current.attitude == "approve" and after.history == before.history
    assert after.priorities_revised and after.current is None and not after.superseded
    assert before.notice == after.notice
    later = replace(row, version=2, basis="reassessed", at=day(57), known_at=day(57))
    report = await read(sample, index=59, ticks=(*CLOCK, Tick(day(58), "free")),
                        comparisons=(row, later), reviews=reviews)
    assert report.reflections[0].current.attitude == "balanced"
    assert report.reflections[0].history[0] == before.current
