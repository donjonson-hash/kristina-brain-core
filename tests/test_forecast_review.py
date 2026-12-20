"""Verify the commitment, chronological cutoff and conservative interpretation of errors."""
from contextlib import asynccontextmanager
from pathlib import Path
from runpy import run_path

import pytest

from kristina_brain import MemoryInterpretation
from kristina_brain import forecast_review as review
from kristina_brain.convictions import discover_convictions
from kristina_brain.forecast_diagnostics import replay

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return run_path(str(EXAMPLES / "forecast_review.py"))


@asynccontextmanager
async def session(demo, path):
    brain = demo["engine"](path)
    await brain.start()
    try:
        for i, text in enumerate(demo["EVENTS"][:2], 1):
            await demo["deliver"](brain, i, text)
        yield brain
    finally:
        await brain.shutdown()


async def test_restarted_history_does_not_move_the_change_point_back_to_the_first_error(tmp_path, demo):
    steps = await demo["phone"](tmp_path / "restart.db")
    assert all(r["prediction"] is None and r["loss"] is None for r in steps[:8])
    assert steps[24]["prediction"]["objection"] < 0.05 and steps[24]["loss"] > 1.5
    assert all(r["diagnosis"]["hypothesis"] == "uncertain" for r in steps[:31])
    assert steps[-1]["diagnosis"]["hypothesis"] == "pattern"
    assert steps[-1]["diagnosis"]["split"] == 24
    assert steps[-1]["loss"] < steps[24]["loss"]


async def test_future_and_other_strategies_cannot_explain_an_earlier_response(tmp_path, demo):
    async with session(demo, tmp_path / "prefix.db") as brain:
        for i in range(1, 10):
            await demo["record"](brain, i, "position" if i < 9 else "other")
        first = await demo["inspect_turn"](brain, 9)
        identity = dict(**demo["PAIR"], scene_id="scene9", delivery_id="d9")
        assert await first.is_current(brain, "demo", **identity)
        for changes in (dict(scene_id="wrong"), dict(partner_id="else"), dict(observer_id="reader"),
                        dict(context_id="vacation"), dict(delivery_id="missing")):
            assert not await first.is_current(brain, "demo", **(identity | changes))
        assert not await first.is_current(brain, "elsewhere", **identity)
        await demo["record"](brain, 10, "objection", index=1)
        await demo["record"](brain, 11, "objection")
        assert not await first.is_current(brain, "demo", **identity)
        later = await demo["inspect_turn"](brain, 9)
        assert later.prediction == first.prediction and later.loss == first.loss
        assert later.diagnosis == first.diagnosis and later.evidence == first.evidence
        assert (await demo["inspect_turn"](brain, 10)).prediction is None
        assert len((await demo["inspect_turn"](brain, 11)).evidence) == 10
        await brain.clear_expectations("demo")
        assert (await demo["inspect_turn"](brain, 9)).status == "unverified"


async def test_missing_or_wrong_snapshot_must_not_be_reconstructed_as_a_forecast(tmp_path, demo):
    async with session(demo, tmp_path / "integrity.db") as brain:
        request = dict(**demo["PAIR"], action=demo["PLAN"], scene_id="s", delivery_id="d", condition_id="a")
        for index in (0, True, 3):
            with pytest.raises(ValueError):
                await review.prepare_forecast(brain, "demo", **request, selected_index=index)
        for i, kwargs in enumerate((dict(tamper=True), dict(gap=True), dict(omit_response=True)), 1):
            await demo["record"](brain, i, "other", **kwargs)
            rejected = await demo["inspect_turn"](brain, i)
            assert rejected.status == "unverified" and not rejected.evidence and rejected.diagnosis is None
        await demo["record"](brain, 4, "position")
        valid = await demo["inspect_turn"](brain, 4)
        assert valid.status == "ok" and valid.verified_span == 1 and valid.diagnosis.scored == 0


async def test_source_loss_revokes_dependent_forecast_and_reviews_do_not_update_beliefs(tmp_path, demo):
    async with session(demo, tmp_path / "sources.db") as brain:
        for i in range(1, 10):
            await demo["record"](brain, i, "position")
        state = await brain.store.get_expectation_state("demo")
        goals = await brain.goals("demo")
        beliefs = await discover_convictions(brain, "demo", observer_id="writer")
        assert (await demo["inspect_turn"](brain, 9)).status == "ok"
        assert state == await brain.store.get_expectation_state("demo")
        assert goals == await brain.goals("demo")
        assert beliefs == await discover_convictions(brain, "demo", observer_id="writer")
        source = (await brain.store.get_memory_entry("demo", "in4"))["source"]
        await brain.interpret_memory("demo", interpretation=MemoryInterpretation(
            source_id="in4", source_revision=source["revision"], zone="semantic",
            interpretation_id="unread", meaning_id=None, expected_version=1,
        ))
        assert (await demo["inspect_turn"](brain, 9)).status == "unverified"


async def test_reset_during_scoring_and_truncated_history_withhold_results(tmp_path, demo, monkeypatch):
    async with session(demo, tmp_path / "race.db") as brain:
        await demo["record"](brain, 1, "position")
        with monkeypatch.context() as patch:
            patch.setattr(review, "_LIMIT", 1)
            assert (await demo["inspect_turn"](brain, 1)).status == "incomplete"
        lookup = brain.store.find_memory_entries

        async def reset(*args, **kwargs):
            rows = await lookup(*args, **kwargs)
            await brain.clear_expectations("demo")
            return rows

        monkeypatch.setattr(brain.store, "find_memory_entries", reset)
        result = await demo["inspect_turn"](brain, 1)
        assert result.status == "stale" and not result.evidence and result.diagnosis is None


def test_return_to_context_needs_a_replicated_effect_and_old_change_must_still_be_visible():
    earlier = (("a", "position"),)
    later = (("b", "objection"),)
    assert replay(earlier * 7 + later * 10 + (("a", "objection"),)).hypothesis == "uncertain"
    assert replay(earlier * 24 + later * 24).hypothesis == "uncertain"
    assert replay(earlier * 16 + later * 16 + earlier * 16).hypothesis == "context"
    reverted = earlier * 24 + (("a", "objection"),) * 30 + earlier * 12
    assert replay(reverted).hypothesis == "uncertain"


def test_competitor_must_win_out_of_sample_in_both_halves():
    cycle = (("a", "position"),) * 2 + (("a", "other"),) * 2
    result = replay(cycle * 16)
    assert result.hypothesis == "model" and result.comparator == "order_two" and result.gain > 0
    assert replay(cycle * 3).hypothesis == "uncertain"
