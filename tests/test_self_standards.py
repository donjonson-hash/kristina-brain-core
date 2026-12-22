"""Standards are revisable without rewriting the ambition or supplying a personal stance."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest
import pytest_asyncio

from kristina_brain.self_inquiry import Tick
from kristina_brain.self_standards import Attempt, Position, _assess, replay

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "self_standards.py"))
day, forecast = DEMO["day"], DEMO["forecast"]


@pytest.fixture
async def sample():
    async with DEMO["scenario"]() as sample:
        yield sample


async def read(sample, *rows, index=67, data=None, positions=()):
    engine, source, key = sample
    return await replay(engine, data if data is not None else source, outlook_basis=key, at=day(index),
                        forecasts=rows, positions=positions)


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def original():
    async with DEMO["scenario"]() as scene:
        question = (await read(scene, index=65)).question
        assert question is not None
        return forecast(question)


async def test_same_notices_can_lead_to_three_paths_or_a_tie(original):
    question = original.target
    assert [f.gap for f in question.evidence] == pytest.approx([0.3, 0.3])
    assert question.aspiration == (("clarity", 0.8), ("rest", 0.8))
    assert question.step == (("clarity", 0.8), ("rest", 0.5))
    for chance, expected, score in ((0.8, "retry", 0.30), (0.9, "tie", 0.34), (1.0, "step", 0.38)):
        row = forecast(question, chance)
        result = _assess(question, row, Tick(day(66), "free"))
        assert [o.net for o in result.options] == pytest.approx([0.34, 0.22, score])
        assert (result.choice.path if result.choice else result.reason) == expected
    better = replace(original, method=Attempt(0.9, 0.02))
    item = _assess(question, better, Tick(day(66), "free"))
    assert item.choice.method == "split-session" and item.choice.standard == question.aspiration
    assert item.choice.net == pytest.approx(0.52)


async def test_lowering_a_threshold_cannot_win_merely_by_moving_the_goalposts(original):
    row = replace(original, step=original.retry)
    item = _assess(row.target, row, Tick(day(66), "free"))
    assert item.choice.path == "retry" and item.choice.net > item.options[2].net
    with pytest.raises(ValueError):
        replace(row, alternative_method=row.current_method)


async def test_unknown_infeasible_or_costly_attempts_never_mean_abandonment(original):
    for row, reason in ((replace(original, step=Attempt(None, 0.02)), "unknown"),
                        (replace(original, capacity=0.01999999999999), "blocked"),
                        (replace(original, limit=None), "unknown"),
                        (replace(original, retry=Attempt(0.01, 0.02), method=Attempt(0, None),
                                 step=Attempt(0, None)), "no_gain")):
        result = _assess(row.target, row, Tick(day(66), "free"))
        assert result.reason == reason and result.choice is None
    constrained = replace(original, step=Attempt(1, 0.021), limit=0.02)
    assert _assess(original.target, constrained, Tick(day(66), "free")).choice.path == "retry"


async def test_repeated_notices_do_not_invent_a_position_or_replace_an_intention(sample, original):
    engine, data, _ = sample
    saved = await engine.memory_source("life", source_id="feedback")
    state = await engine.store.load_fast_state("life")
    repeated = replace(data, prospects=data.prospects[::-1] * 2, observations=data.observations * 2,
                       ticks=data.ticks[::-1] * 2)
    report = await read(sample, original, original, data=repeated)
    assert report.history == (report.current,) and report.current.choice.path == "step"
    assert report.standard == original.target.step
    assert report.current.question.formation.intention.profile == original.target.aspiration
    assert report.stance("self_acceptance") is None and report.stance("pursuit") is None
    assert await engine.memory_source("life", source_id="feedback") == saved
    assert await engine.store.load_fast_state("life") == state


async def test_one_review_of_two_actions_or_two_copies_of_one_act_are_insufficient(sample):
    _, data, _ = sample
    clock = tuple(t for t in data.ticks if t.at != day(60))
    assert (await read(sample, data=replace(data, ticks=clock))).question is None
    repeated = replace(data, observations=(data.observations[0],) * 2)
    assert (await read(sample, data=repeated, index=3706)).question is None


async def test_forced_or_prompted_choice_cannot_supply_a_second_notice(sample):
    _, data, _ = sample
    one, two = data.observations
    forced = replace(two, case=replace(two.case, free=False))
    assert (await read(sample, data=replace(data, observations=(one, forced)))).question is None
    clock = tuple(replace(t, trigger="cue") if t.at == day(64) else t for t in data.ticks)
    assert (await read(sample, data=replace(data, ticks=clock), index=71)).question is None


async def test_separate_cuts_and_no_laundering_of_a_prompted_reassessment(sample, original):
    _, data, _ = sample
    assert (await read(sample, index=64)).question is None
    before = await read(sample, original, index=66)
    assert before.question == original.target and not before.history
    clock = tuple(replace(t, trigger="prompt") if t.at == day(66) else t for t in data.ticks)
    assert not (await read(sample, original, data=replace(data, ticks=clock), index=71)).history


async def test_counterexample_changes_the_next_step_without_rewriting_the_previous_result(sample, original):
    _, data, _ = sample
    stage = DEMO["DEMO"]
    later = stage["opportunity"](data.outlooks[0], 67)
    rest = stage["choose"](later.scene, 68, deadline=False)
    revised = replace(data, observations=(*data.observations, rest), prospects=(*data.prospects, later))
    report = await read(sample, original, data=revised, index=71)
    assert report.history[0].choice.standard == original.target.step and report.current is None
    assert report.question.evidence[-1].result == "closer"
    assert dict(report.question.step) == pytest.approx({"clarity": 0.75, "rest": 0.6})


async def test_revision_replaces_current_only_after_fresh_grounds_and_a_new_free_tick(sample, original):
    later = replace(original, version=2, basis="estimate-2", at=day(67), known_at=day(68),
                    method=Attempt(0.9, 0.02))
    waiting = await read(sample, later, original, index=70)
    assert waiting.current is None and waiting.history[0].choice.path == "step"
    result = await read(sample, original, later, index=71)
    assert result.history[:1] == waiting.history and result.current.choice.path == "method"
    assert result.standard == result.question.aspiration


async def test_retired_intention_cannot_be_revived_by_a_historical_notice(sample, original):
    _, data, _ = sample
    row, = data.outlooks
    revised = replace(row, version=2, basis="withdraw-budget", at=day(63), known_at=day(63), limit=0.01)
    updated = replace(data, outlooks=(row, revised))
    assert (await read(sample, data=updated)).question is None
    with pytest.raises(ValueError):
        await read(sample, original, data=updated)


async def test_independent_acceptance_pursuit_and_later_withdrawal(sample, original):
    item = (await read(sample, original)).current
    accepted = Position(item, original.author, "self_acceptance", True, "accept-self", 1, day(67), day(67))
    pursuit = Position(item, original.author, "pursuit", True, "keep-aim", 1, day(68), day(68))
    stop = replace(pursuit, version=2, basis="leave-aim", value=False, at=day(69), known_at=day(70))
    history = [stop, accepted, pursuit, accepted]
    first = await read(sample, original, positions=history, index=68)
    assert first.stance("self_acceptance") is True and first.stance("pursuit") is None
    continuing = await read(sample, original, positions=history, index=70)
    assert continuing.stance("pursuit") is True and continuing.standard == original.target.step
    withdrawn = await read(sample, original, positions=history, index=71)
    assert withdrawn.stance("pursuit") is False and withdrawn.stance("self_acceptance") is True
    assert withdrawn.standard is None and withdrawn.history == first.history
    assert withdrawn.positions == (accepted, pursuit, stop)


async def test_forged_step_wrong_owner_and_reused_grounds_fail(sample, original):
    with pytest.raises(ValueError):
        replace(original, author="another")
    with pytest.raises(ValueError):
        replace(original, step=Attempt(float("nan"), 0.01))
    false_goal = replace(original.target, step=original.target.aspiration)
    for rows in ((replace(original, target=false_goal),), (replace(original, basis=sample[1].prospects[0].basis),),
                 (replace(original, version=2),), (original, replace(original, limit=0.1))):
        with pytest.raises(ValueError):
            await read(sample, *rows)
