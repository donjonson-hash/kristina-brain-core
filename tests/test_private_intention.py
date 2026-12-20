"""Test the decision separately from the task queue and any permission to act."""
import asyncio
import os
from datetime import timedelta
from unittest.mock import patch
from uuid import uuid4

import pytest
from test_impulse import ENABLED, pause
from test_preview_isolation import session, snapshot

from kristina_brain import Appraisal, MemorySource
from kristina_brain.private_intention import begin_deliberation
from kristina_brain.respite import choose_respite, preview_respite


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "private.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def seed(brain, scope, prediction=0.95, *, competitor=False):
    for key, words, probability, reaction in [
        ("letter", "На столе лежит конверт.", prediction, "concern"),
        ("book", "В книге осталась закладка.", 0.5, "neutral"),
    ][:2 if competitor else 1]:
        await brain.ingest_message(
            scope_id=scope, event_id=key, user_input=words,
            explicit_appraisal=Appraisal(reaction, 0.75, words, "keep", key, ""),
        )
        await brain.record_memory_source(scope, source=MemorySource(
            source_id=f"source.{key}", event_id=key, observer_id="writer", author_id="editor",
            channel="observation", kind="observed", occurred_at=brain.clock.now_utc(),
        ))
        await brain.open_expectation(
            scope, expectation_id=key, key=key, source_event_id=key, prediction=probability,
        )
    fast = await brain.store.load_fast_state(scope)
    fast["state"]["curiosity"] = 0.75
    await brain.store.save_fast_state_atomic(scope, fast)
    receipt = await pause(brain, scope)
    return receipt, await begin_deliberation(brain, receipt, observer_id="writer")


async def sample(brain, study, receipt, minute):
    brain.clock.set_utc(receipt.until + timedelta(minutes=minute))
    return await study.observe(brain)


@pytest.mark.parametrize("prediction,expected", [(0.95, "review_basis"), (0.50, "compare_outcomes"), (0.83, None)])
async def test_same_emotional_source_two_steps_or_abstention(database, prediction, expected):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        receipt, study = await seed(brain, scope, prediction)
        original = await snapshot(brain.store, scope)
        with patch.object(brain, "heartbeat_tick", side_effect=AssertionError("live heartbeat")):
            rows = [await sample(brain, study, receipt, m) for m in range(-1, 14)]
        assert rows[0].status == "resting" and rows[0].intention is None
        assert all(row.impulse.focus == "letter" for row in rows[-6:])
        plans = [row.intention for row in rows if row.status == "formed"]
        if expected is None:
            assert not plans and all(row.status == "declined" for row in rows[-6:])
        else:
            (plan,) = plans
            assert (plan.operation, plan.source_id, plan.expectation_id) == (expected, "source.letter", "letter")
            assert plan.formed_at - next(row.impulse.at for row in rows if row.status == "considering") == timedelta(minutes=5)
            assert "letter" not in repr(plan)
        assert await snapshot(brain.store, scope) == original


async def test_competing_focus_does_not_replace_the_step_or_inherit_its_age(database):
    async with session(database, ENABLED) as brain:
        receipt, study = await seed(brain, uuid4().hex, competitor=True)
        rows = [await sample(brain, study, receipt, i) for i in range(36)]
        first, second = [r for r in rows if r.status == "formed"]
        assert first.intention.expectation_id == "letter" and second.intention.expectation_id == "book"
        assert any(r.impulse.focus == "book" and r.intention == first.intention for r in rows)
        released = next(r for r in rows if r.status == "released")
        assert released.intention is None and released.impulse.at == rows[rows.index(released) - 1].release_if_unsupported_at
        assert second.impulse.at >= released.impulse.at + timedelta(minutes=6)


async def test_duplicate_reads_never_build_support_and_a_gap_ends_it(database):
    async with session(database, ENABLED) as brain:
        receipt, study = await seed(brain, uuid4().hex)
        for i in range(5):
            row = await sample(brain, study, receipt, i)
        assert row.status == "considering"
        assert await asyncio.gather(*(study.observe(brain) for _ in range(7))) == [row] * 7
        brain.clock.advance(seconds=-1)
        with pytest.raises(ValueError):
            await study.observe(brain)
        lost = await sample(brain, study, receipt, 10)
        assert lost.impulse.focus == "letter" and lost.status == "closed" and lost.intention is None
        with pytest.raises(ValueError):
            await study.observe(brain)


@pytest.mark.parametrize("change", ["turn", "revision", "new_pause"])
async def test_even_same_tick_invalidation_overrides_a_held_plan(database, change):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        receipt, study = await seed(brain, scope)
        for i in range(11):
            row = await sample(brain, study, receipt, i)
        assert row.status == "held"
        if change == "turn":
            await brain.ingest_message(scope_id=scope, event_id="other", user_input="Снова звонок.")
        elif change == "revision":
            await brain.clear_expectations(scope)
        else:
            await choose_respite(brain, scope, await preview_respite(brain, scope), minutes=15)
        invalid = await study.observe(brain)
        assert invalid.status == "stale" and invalid.intention is None and not invalid.impulse.candidates
        with pytest.raises(ValueError):
            await study.observe(brain)


async def test_cannot_borrow_a_watch_or_start_after_attention_is_visible(database):
    async with session(database, ENABLED) as brain:
        receipt, study = await seed(brain, uuid4().hex)
        async with session(database, ENABLED) as other:
            with pytest.raises(ValueError):
                await study.observe(other)
        brain.clock.advance(minutes=1)
        with pytest.raises(ValueError):
            await begin_deliberation(brain, receipt, observer_id="writer")
