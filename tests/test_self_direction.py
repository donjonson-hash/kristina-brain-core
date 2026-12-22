"""A private evaluation does not compel action or determine its direction."""
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain.change_appraisal import Outcome, replay
from kristina_brain.preference_change import Position
from kristina_brain.self_direction import Route, at_time
from kristina_brain.self_inquiry import Tick

DEMO = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "self_direction.py"))
day, CLOCK, forecast = DEMO["day"], DEMO["CLOCK"], DEMO["forecast"]


@pytest.fixture
async def sample():
    async with DEMO["scenario"]() as scene:
        yield scene


async def read(scene, *rows, ticks=CLOCK, index=57):
    return await at_time(scene.engine, scene.history, ticks=ticks, at=day(index),
                         preferences=scene.preferences, comparisons=(scene.target.comparison,), outlooks=rows)


async def reassess(scene, *, outcomes=None, preferences=None):
    comparison = scene.target.comparison
    if outcomes is not None:
        comparison = replace(comparison, outcomes=outcomes)
    if preferences is None:
        preferences = scene.preferences
    report = await replay(scene.engine, scene.history, ticks=CLOCK, at=day(55),
                          preferences=preferences, comparisons=(comparison,))
    return replace(scene, target=report.reflections[0].current, preferences=preferences)


async def test_same_negative_assessment_can_support_three_directions_or_none(sample):
    saved = await sample.engine.memory_source("life", source_id="feedback")
    fast = await sample.engine.store.load_fast_state("life")
    assert sample.target.score == pytest.approx(-0.2)
    assert not (await read(sample)).history
    cases = [((0.9, 0.1, 0.1), "keep", 0.16), ((0.1, 0.9, 0.1), "restore", 0.34),
             ((0.1, 0.1, 0.9), "combine", 0.52)]
    for chances, direction, expected in cases:
        item, = (await read(sample, forecast(sample.target, chances))).current
        assert item.intention.direction == direction and item.intention.net == pytest.approx(expected)
        assert item.ideal == (("clarity", 0.8), ("rest", 0.8))
        assert (item.ideal == item.intention.profile) == (direction == "combine")
    assert await sample.engine.memory_source("life", source_id="feedback") == saved
    assert await sample.engine.store.load_fast_state("life") == fast


async def test_equal_routes_different_independent_priorities(sample):
    directions = []
    for n in (1, 3, 2):
        scene = await reassess(sample, preferences=DEMO["PREVIOUS"]["priorities"](n))
        row = forecast(scene.target, (0.9, 0.9, 0.1))
        item, = (await read(scene, row)).current
        directions.append(item.intention.direction if item.intention else item.reason)
    assert directions == ["restore", "keep", "tie"]


async def test_existing_profile_needs_no_active_preservation_if_it_will_persist(sample):
    row = forecast(sample.target, (1, 0, 0))
    maintained = replace(row, baseline=(("rest", 0.2), ("clarity", 0.8)))
    assert (await read(sample, row)).current[0].intention.direction == "keep"
    stopped, = (await read(sample, maintained)).current
    assert stopped.intention is None and stopped.reason == "blocked"
    assert stopped.options[0].gain == 0


async def test_limits_and_infeasibility_leave_the_hypothesis_intact(sample):
    row = forecast(sample.target)
    for changed in (replace(row, limit=0.01999999999999), replace(row, capacity=0.01), forecast(sample.target, (0, 0, 0))):
        item, = (await read(sample, changed)).current
        assert item.intention is None and item.reason == "blocked"
        assert item.ideal == (("clarity", 0.8), ("rest", 0.8))
    exact = replace(row, limit=0.02, capacity=0.02)
    assert (await read(sample, exact)).current[0].intention.direction == "combine"


async def test_cost_paid_even_on_failure_and_no_arbitrary_tie_break(sample):
    expensive = forecast(sample.target, (0.05, 0.025, 0.02))
    tie = forecast(sample.target, (0.6, 0.3, 0.2))
    safe = replace(expensive, baseline=(("clarity", 0.8), ("rest", 0.8)))
    for row, reason in ((expensive, "no_gain"), (tie, "tie"), (safe, "no_gain")):
        item, = (await read(sample, row)).current
        assert item.intention is None and item.reason == reason


async def test_missing_competitor_and_unknown_appraisal_are_not_zero(sample):
    row = forecast(sample.target)
    for changed in (replace(row, routes=(Route("restore", 1, 0), Route("keep", 0, None))),
                    replace(row, baseline=(("clarity", None), ("rest", 0.2))), replace(row, limit=None)):
        item, = (await read(sample, changed)).current
        assert item.reason == "unknown" and item.intention is None
    unknown = await reassess(sample, preferences=())
    item, = (await read(unknown, forecast(unknown.target))).current
    assert unknown.target.score is None and item.reason == "unknown" and item.intention is None


async def test_no_third_option_when_the_best_profile_already_exists(sample):
    scene = await reassess(sample, outcomes=(Outcome("clarity", 0.2, 0.8), Outcome("rest", 0.1, 0.7)))
    row = forecast(scene.target, (0.9, 0.1, 1))
    item, = (await read(scene, row)).current
    assert [o.direction for o in item.options] == ["keep", "restore"]
    assert item.intention.profile == item.ideal
    same = await reassess(sample, outcomes=(Outcome("clarity", 0.2, 0.2), Outcome("rest", 0.8, 0.8)))
    result, = (await read(same, forecast(same.target))).current
    assert result.reason == "indistinct" and result.intention is None


@pytest.mark.parametrize("trigger", ["prompt", "cue", None])
async def test_waiting_does_not_turn_a_prompt_into_an_independent_choice(sample, trigger):
    clock = (*CLOCK[:2], replace(CLOCK[2], trigger=trigger), Tick(day(90), "free"))
    assert not (await read(sample, forecast(sample.target), ticks=clock, index=91)).history


async def test_strict_time_cuts_and_superseded_forecast(sample):
    row = forecast(sample.target)
    assert not (await read(sample, row, index=56)).history
    late = replace(row, known_at=day(56))
    assert not (await read(sample, late)).history
    new = replace(row, version=2, at=day(57), known_at=day(58), basis="new-plan", limit=0.01)
    clock = (*CLOCK, Tick(day(59), "free"))
    before = await read(sample, new, row, index=58, ticks=clock)
    waiting = await read(sample, new, row, index=59, ticks=clock)
    after = await read(sample, row, new, index=60, ticks=clock)
    assert before.current[0].intention.direction == "combine"
    assert waiting.history == before.history == after.history[:1] and not waiting.current
    assert after.current == after.history[1:] and after.current[0].reason == "blocked"
    missed = await read(sample, row, new, index=60, ticks=(*CLOCK[:2], clock[-1]))
    assert missed.history == after.current


async def test_changed_priority_retires_but_does_not_rewrite_intention(sample):
    row = forecast(sample.target)
    old = await read(sample, row)
    revision = replace(sample.preferences[0], version=2, basis="reconsider", at=day(57), known_at=day(58),
                       position=Position(frozenset({"break"})))
    changed = replace(sample, preferences=(*sample.preferences, revision))
    later = await read(changed, row, index=59)
    assert later.history == old.history and not later.current
    with pytest.raises(ValueError):
        await read(changed, replace(row, at=day(59), known_at=day(59)), index=60)


async def test_replay_requires_exact_appraisal_independent_grounds_and_unique_versions(sample):
    row = forecast(sample.target)
    reverse = replace(row, routes=row.routes[::-1], baseline=row.baseline[::-1])
    assert await read(sample, row, reverse, ticks=reversed(CLOCK * 2)) == await read(sample, row)
    for invalid in ((replace(row, version=2),), (row, replace(row, limit=0.1)),
                    (replace(row, basis=sample.target.comparison.basis),),
                    (replace(row, basis=sample.preferences[0].basis),),
                    (replace(row, target=replace(sample.target, score=0.5)),)):
        with pytest.raises(ValueError):
            await read(sample, *invalid)
    with pytest.raises(ValueError):
        await read(sample, row, ticks=(*CLOCK, replace(CLOCK[2], trigger="prompt")))


def test_invalid_inputs_cannot_redirect_or_backdate_choice(sample):
    row = forecast(sample.target)
    for changes in (dict(author="other"), dict(at=sample.target.tick.at), dict(capacity=float("nan")),
                    dict(routes=row.routes * 2), dict(baseline=(("rest", 1), ("obedience", 1)))):
        with pytest.raises(ValueError):
            replace(row, **changes)
