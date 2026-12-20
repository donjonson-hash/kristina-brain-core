"""Price the same unresolved observation without running work or seeing its outcome."""
import os
from datetime import timedelta
from unittest.mock import patch
from uuid import uuid4

import pytest
from test_impulse import ENABLED, pause
from test_preview_isolation import session, snapshot
from test_private_intention import sample

from kristina_brain import Appraisal, MemorySource
from kristina_brain.intention_cost import Prices, begin_cost_study


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    if request.param == "sqlite":
        return tmp_path / "cost.db"
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("PostgreSQL runs in CI")
    return os.environ["TEST_DATABASE_URL"]


async def observation(brain, scope, event, *, kind="observed", future=False, current=False):
    brain.clock.advance(seconds=1)
    words = "На столе лежит конверт."
    await brain.ingest_message(
        scope_id=scope, event_id=event, user_input=words,
        explicit_appraisal=Appraisal("concern" if current else "neutral", 0.75 if current else 0.1,
                                     words, "keep", "letter", ""),
    )
    await brain.record_memory_source(scope, source=MemorySource(
        source_id=f"source.{event}", event_id=event, observer_id="writer", author_id="editor",
        channel="observation", kind=kind,
        occurred_at=brain.clock.now_utc() + timedelta(days=int(future)),
    ))


async def series(brain, scope, defect=None, *, constant=False):
    """The sixteenth pair is pivotal. Never resolve the current expectation."""
    for i in range(15 if defect == "short" else 16):
        change = defect if i == 15 else None
        source = f"start.{i}"
        if change == "reuse":
            # A legitimate dialogue turn can close one expectation and open another.
            # These two positions must not count as independent observations here.
            source = "end.14"
        else:
            await observation(brain, scope, source, kind="reported" if change == "report" else "observed")
        await brain.open_expectation(
            scope, expectation_id=f"old.{i}", key="book" if change == "topic" else "letter",
            source_event_id=source, prediction=0.7 if change == "prediction" else 0.5,
        )
        await observation(brain, scope, f"end.{i}", kind="confirmed", future=change == "future")
        outcome = "occurred" if constant or i % 2 else "did_not_occur"
        await brain.resolve_expectation(
            scope, expectation_id=f"old.{i}", outcome_event_id=f"end.{i}",
            outcome="withdrawn" if change == "withdrawn" else outcome,
        )
    await observation(brain, scope, "current", current=True)
    await brain.open_expectation(scope, expectation_id="current", key="letter",
                                 source_event_id="current", prediction=0.5)
    fast = await brain.store.load_fast_state(scope)
    fast["state"]["curiosity"] = 0.75
    await brain.store.save_fast_state_atomic(scope, fast)
    return await pause(brain, scope)


async def test_prices_change_the_decision_without_changing_attention_or_spending(database):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        receipt = await series(brain, scope)
        before = await snapshot(brain.store, scope)
        with patch.object(brain, "heartbeat_tick", side_effect=AssertionError("live heartbeat")):
            normal, dear, impossible = [
                await begin_cost_study(brain, receipt, observer_id="writer", prices=p)
                for p in (Prices(), Prices(review=0.018, compare=0.018), Prices(review=1.0, compare=1.0))
            ]
            adopted, considering = [], []
            for minute in range(-1, 14):
                rows = [await sample(brain, study, receipt, minute) for study in (normal, dear, impossible)]
                row, expensive, blocked = rows
                assert row.impulse == expensive.impulse == blocked.impulse
                assert expensive.intention is None and blocked.intention is None
                if row.impulse.focus is None:
                    assert normal.assessment(row).reason == "no_focus"
                    continue
                assert row.impulse.focus == "current"
                choice = normal.assessment(row)
                assert choice.reason == "chosen" and choice.selected == "compare_outcomes"
                assert choice.defer_loss == pytest.approx(0.25)
                for study, reading, reason in ((dear, expensive, "no_gain"), (impossible, blocked, "unavailable")):
                    result = study.assessment(reading)
                    assert result.reason == reason and result.selected is None
                if row.status == "considering":
                    considering.append(row.impulse.at)
                if row.status == "formed":
                    adopted.append(row.intention)
            (plan,) = adopted
            assert plan.operation == "compare_outcomes" and plan.source_id == "source.current"
            assert plan.formed_at == considering[0] + timedelta(minutes=5)
            # At the ninth forecast only three earlier 1 -> 0 transitions are known.
            # Scoring it on its own fit, or on all 16 points, gives a smaller error.
            compare = next(q for q in choice.quotes if q.operation == "compare_outcomes")
            assert compare.loss == pytest.approx(sum(1 / n**2 for n in (5, 6, 6, 7, 7, 8, 8, 9)) / 8)
            with pytest.raises(ValueError):
                normal.assessment(expensive)
        assert await snapshot(brain.store, scope) == before


async def test_constant_history_favours_review_but_near_tie_does_not_force_a_choice(database):
    async with session(database, ENABLED) as brain:
        receipt = await series(brain, uuid4().hex, constant=True)
        standard = await begin_cost_study(brain, receipt, observer_id="writer")
        # Both operations now cost 0.03. Both improve the original forecast.
        tied = await begin_cost_study(brain, receipt, observer_id="writer",
                                      prices=Prices(review=0.001875, compare=0.002))
        for minute in range(12):
            first = await sample(brain, standard, receipt, minute)
            second = await sample(brain, tied, receipt, minute)
            assert first.impulse == second.impulse and second.intention is None
        assert first.intention.operation == "review_basis"
        result = tied.assessment(second)
        assert result.reason == "close" and result.selected is None
        assert all(quote.net > 0 for quote in result.quotes)


@pytest.mark.parametrize("defect", ["short", "topic", "prediction", "report", "withdrawn", "future", "reuse"])
async def test_one_ineligible_pair_cannot_complete_the_history(database, defect):
    async with session(database, ENABLED) as brain:
        receipt = await series(brain, uuid4().hex, defect)
        study = await begin_cost_study(brain, receipt, observer_id="writer")
        rows = [await sample(brain, study, receipt, minute) for minute in range(12)]
        assert all(row.intention is None for row in rows)
        assert rows[-1].impulse.focus == "current"
        result = study.assessment(rows[-1])
        assert result.reason == "no_history" and result.selected is None and result.defer_loss is None


@pytest.mark.parametrize("interrupt", ["revision", "gap"])
async def test_cost_evidence_cannot_survive_invalidation_or_a_missing_minute(database, interrupt):
    scope = uuid4().hex
    async with session(database, ENABLED) as brain:
        receipt = await series(brain, scope)
        study = await begin_cost_study(brain, receipt, observer_id="writer")
        for minute in range(12):
            row = await sample(brain, study, receipt, minute)
        assert row.intention is not None and await study.observe(brain) == row
        if interrupt == "revision":
            await brain.clear_expectations(scope)
        else:
            brain.clock.advance(minutes=2)
        stopped = await study.observe(brain)
        assert stopped.status == ("stale" if interrupt == "revision" else "closed")
        assert stopped.intention is None
        with pytest.raises(ValueError):
            study.assessment(row)
        with pytest.raises(ValueError):
            study.assessment(stopped)
        with pytest.raises(ValueError):
            await study.observe(brain)


@pytest.mark.parametrize("field", ["review", "compare"])
@pytest.mark.parametrize("bad", [0, -0.01, 1.01, True, float("nan"), float("inf")])
def test_prices_require_positive_finite_units(field, bad):
    with pytest.raises(ValueError):
        Prices(**{field: bad})
