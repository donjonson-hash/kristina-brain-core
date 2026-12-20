"""Model time determines the private choice. Only the current read can resolve it."""
from datetime import UTC, datetime, timedelta
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import test_image_feedback as feedback
from test_image_value import prepare
from test_preview_isolation import snapshot

from kristina_brain import MemoryInterpretation
from kristina_brain.image_affect import Feeling
from kristina_brain.image_value import Revisit, Value, _first_choice

world = feedback.world


async def start(brain, scope, code="j3", case="one_day"):
    cycle = await prepare(brain, scope, case, timed_revisit=True)
    first = await cycle.observe()
    judge = AsyncMock(return_value=Feeling.parse(code))
    await cycle.appraise_image(first, judge)
    return cycle, first, judge


async def test_reading_the_first_eligible_minute_cannot_force_a_return(world):
    brain, scope = world
    cycle, first, _ = await start(brain, scope)
    for age in (120, 121):
        brain.clock.set_utc(first.at + timedelta(minutes=age))
        frame = await cycle.observe()
        assert frame.revisit.selected_at is frame.revisit.image is None
        assert await cycle.observe() is frame
        assert not await frame.revisit.is_current(brain, scope, observer_id="writer")
    brain.clock.set_utc(first.at + timedelta(minutes=180))
    result = (await cycle.observe()).revisit
    assert result.status == "returned" and result.image is first.imagination.composition.image
    assert first.at + timedelta(minutes=121) < result.selected_at < brain.clock.now_utc()


async def test_late_read_resolves_a_past_choice_once_without_refreshing_the_joy(world):
    brain, scope = world
    cycle, first, judge = await start(brain, scope)
    before = await snapshot(brain.store, scope)
    brain.clock.advance(minutes=300)
    frame = await cycle.observe()
    result = frame.revisit
    assert result.status == "returned" and result.basis == "affect"
    assert result.image is first.imagination.composition.image and result.created_at == first.at
    assert timedelta(minutes=121) < result.selected_at - first.at < timedelta(minutes=180)
    assert frame.at == brain.clock.now_utc() == first.at + timedelta(minutes=300)
    assert frame.reading is frame.work is frame.outreach is frame.imagination is None
    assert await result.is_current(brain, scope, observer_id="writer")
    assert not await result.is_current(brain, scope, observer_id="other")
    assert await cycle.observe() is frame
    pulse, = await cycle.image_contributions(frame)
    assert pulse.created_at == first.at and 0 < pulse.delta["happiness"] < 0.01
    with pytest.raises(ValueError):
        await cycle.appraise_image(frame, judge)
    judge.assert_awaited_once_with(result.image)
    brain.clock.advance(minutes=1)
    spent = (await cycle.observe()).revisit
    assert spent.status == "spent" and spent.image is spent.selected_at is None
    assert not await result.is_current(brain, scope, observer_id="writer")
    assert await snapshot(brain.store, scope) == before


async def test_history_can_sustain_a_timed_return_without_joy(world):
    brain, scope = world
    cycle, first, _ = await start(brain, scope, "n0", "two_days")
    brain.clock.advance(minutes=300)
    frame = await cycle.observe()
    result = frame.revisit
    assert result.basis == "history" and result.image is first.imagination.composition.image
    assert first.at + timedelta(minutes=121) < result.selected_at < frame.at
    assert not any((await cycle.image_state(frame)).delta.values())


async def test_neutral_image_without_previous_interest_can_remain_unselected(world):
    brain, scope = world
    cycle, _, _ = await start(brain, scope, "n0")
    brain.clock.advance(minutes=300)
    frame = await cycle.observe()
    assert frame.revisit.status == "weak"
    assert frame.revisit.image is frame.revisit.selected_at is frame.revisit.basis is None


async def test_expiry_overrides_even_a_strong_unobserved_response(world):
    brain, scope = world
    cycle, _, _ = await start(brain, scope)
    brain.clock.advance(minutes=480)
    frame = await cycle.observe()
    assert frame.revisit.status == "expired"
    assert frame.revisit.selected_at is frame.revisit.image is None
    assert not frame.revisit.options and not await cycle.image_contributions(frame)


async def test_revocation_after_possible_choice_prevents_late_disclosure(world):
    brain, scope = world
    cycle, first, _ = await start(brain, scope)
    detail = first.imagination.composition.image.detail
    brain.clock.advance(minutes=180)
    await brain.interpret_memory(scope, interpretation=MemoryInterpretation(
        source_id=detail.source_id, source_revision=detail.revision, interpretation_id="withdraw",
        zone="semantic", expected_version=1, meaning_id=None,
    ))
    brain.clock.advance(minutes=120)
    frame = await cycle.observe()
    assert frame.status == "stale" and frame.revisit is frame.imagination is None
    with pytest.raises(ValueError):
        await cycle.observe()


async def test_timing_depends_on_state_but_not_read_cadence(tmp_path, monkeypatch):
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    probe = run_path(str(folder / "image_timing_probe.py"))
    controls, swaps = await probe["controls"](tmp_path)
    chosen = {(curiosity, code): minute for curiosity, code, minute, _ in controls}
    assert chosen[0.85, "j2"] < chosen[0.50, "j2"] < chosen[0.25, "j2"]
    assert chosen[0.85, "j1"] is not None and chosen[0.50, "j1"] is None
    for _, _, minute, reads in controls:
        if minute is not None:
            assert reads[0] == minute < reads[-1]
    assert swaps[0]["minute"] == swaps[1]["minute"]



@pytest.mark.parametrize("break_kind", ["switch", "tie", "quiet", "basis"])
async def test_partial_attention_cannot_carry_across_a_break(break_kind):
    # Synthetic minute series. Each uninterrupted stretch would be too short alone.
    start = datetime(2026, 12, 20, 12, tzinfo=UTC)
    old = SimpleNamespace(at=start - timedelta(hours=3))
    new = SimpleNamespace(at=old.at + timedelta(minutes=1))
    options = tuple(Value(t.at, (), 0.5, 0.025) for t in (old, new))

    def evaluate(at):
        if at == start + timedelta(minutes=8):
            if break_kind in ("tie", "quiet"):
                return Revisit(break_kind)
            if break_kind == "basis":
                return Revisit("returned", 0.5, options, old, at, basis="history")
            return Revisit("returned", 0.5, options, new, at, basis="affect")
        return Revisit("returned", 0.5, options, old, at, basis="affect")

    pending = await _first_choice(start, start + timedelta(minutes=14), evaluate)
    assert pending.status == "waiting" and pending.selected_at is pending.image is None
    later = await _first_choice(start, start + timedelta(minutes=30), evaluate)
    assert later.created_at == old.at and later.selected_at > start + timedelta(minutes=14)
