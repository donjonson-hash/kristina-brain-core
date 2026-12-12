"""The same observation can carry different information in different relationships."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.expectations import ExpectationConflict

KEY = "shared_shift"
FIRST = "npc:caretaker:p:1"
SECOND = "npc:caretaker:p:2"
EMPTY: dict[str, Any] = {"pending": [], "beliefs": {}, "history": []}


async def _start(path: Path) -> BrainEngine:
    clock = FixedClock(datetime(2026, 1, 1, 12, tzinfo=UTC))
    engine = BrainEngine(AsyncSQLiteStateStore(path), clock=clock)
    await engine.start()
    return engine


async def _event(brain: BrainEngine, scope: str, event: str) -> None:
    result = await brain.ingest_message(
        scope_id=scope,
        event_id=event,
        user_input="Private input that should not appear in expectation memory.",
        affect_scope="npc:caretaker:shared",
    )
    assert result["event_applied"]


async def test_delayed_evidence_survives_restart_and_shared_affect(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    brain = await _start(path)
    try:
        # Shared emotions and identical ids. Only the observed outcomes differ.
        for scope, outcome in [(FIRST, "did_not_occur"), (SECOND, "occurred")]:
            for n in range(2):
                await _event(brain, scope, f"request-{n}")
                await brain.open_expectation(
                    scope, expectation_id=f"shift-{n}", key=KEY, source_event_id=f"request-{n}"
                )
                await _event(brain, scope, f"roster-{n}")
                await brain.resolve_expectation(
                    scope, expectation_id=f"shift-{n}", outcome_event_id=f"roster-{n}", outcome=outcome
                )
            await _event(brain, scope, "next")
            await brain.open_expectation(scope, expectation_id="next-shift", key=KEY, source_event_id="next")
            for n in range(25):
                await _event(brain, scope, f"unrelated-{n}")
    finally:
        await brain.shutdown()

    brain = await _start(path)
    try:
        for scope, prior, posterior in [(FIRST, 0.25, 0.4), (SECOND, 0.75, 0.8)]:
            before = await brain.expectations(scope)
            assert before["pending"][0]["prediction"] == prior
            assert len(before["history"]) == 2
            await _event(brain, scope, "signed-in")
            result = await brain.resolve_expectation(
                scope, expectation_id="next-shift", outcome_event_id="signed-in", outcome="occurred"
            )
            assert result["pending"] == []
            assert result["history"][-1]["prediction_error"] == 1 - prior
            assert result["beliefs"][KEY]["probability"] == posterior
            assert "Private input" not in json.dumps(result)
        assert (await brain.clear_expectations(FIRST))["applied"]
        assert await brain.expectations(FIRST) == EMPTY
        assert not (await brain.clear_expectations(FIRST))["applied"]
        assert (await brain.expectations(SECOND))["beliefs"][KEY]["positive"] == 3
        assert (await brain.store.get_dialogue_state(FIRST) or {})["last_user_event_id"] == "signed-in"
    finally:
        await brain.shutdown()


async def test_no_evidence_from_an_assumption_an_unknown_result_or_a_withdrawal(tmp_path: Path) -> None:
    brain = await _start(tmp_path / "state.db")
    try:
        await _event(brain, FIRST, "question")
        args = dict(expectation_id="shift", key=KEY, source_event_id="question")
        for invalid in (True, float("nan"), float("inf"), -0.01, 1.1):
            with pytest.raises(ValueError):
                await brain.open_expectation(FIRST, **args, prediction=invalid)
        await brain.open_expectation(FIRST, **args, prediction=0.9)
        assert not (await brain.open_expectation(FIRST, **args, prediction=0.9))["applied"]
        with pytest.raises(ExpectationConflict):
            await brain.open_expectation(FIRST, **args, prediction=0.4)
        with pytest.raises(ExpectationConflict):
            await brain.open_expectation(FIRST, expectation_id="other", key=KEY, source_event_id="question")
        await _event(brain, SECOND, "foreign")
        for invalid_id in ("question", "foreign", "unseen"):
            with pytest.raises(ExpectationConflict):
                await brain.resolve_expectation(
                    FIRST, expectation_id="shift", outcome_event_id=invalid_id, outcome="occurred"
                )
        await _event(brain, FIRST, "unclear")
        unresolved = await brain.resolve_expectation(
            FIRST, expectation_id="shift", outcome_event_id="unclear", outcome="unknown"
        )
        assert not unresolved["applied"] and not unresolved["beliefs"]
        assert unresolved["pending"][0]["prediction"] == 0.9
        await _event(brain, FIRST, "cancel")
        result = await brain.resolve_expectation(
            FIRST, expectation_id="shift", outcome_event_id="cancel", outcome="withdrawn"
        )
        assert not result["beliefs"] and not result["pending"]
        assert result["history"][-1]["prediction_error"] is None
    finally:
        await brain.shutdown()


async def test_only_confirmed_current_reply_can_be_linked_and_outcome_counts_once(tmp_path: Path) -> None:
    brain = await _start(tmp_path / "state.db")
    try:
        await _event(brain, FIRST, "invite")
        args = dict(expectation_id="help", key="offered_help", source_event_id="invite")
        turn = dict(scope_id=FIRST, reply_text="Shall I take the next shift?")
        assert (await brain.record_assistant_reply(**turn, reply_id="sent"))["accepted"]
        assert not (await brain.record_assistant_reply(**turn, reply_id="blocked"))["accepted"]
        assert await brain.expectations(FIRST) == EMPTY
        with pytest.raises(ExpectationConflict):
            await brain.open_expectation(FIRST, **args, delivered_reply_id="blocked")
        await brain.open_expectation(FIRST, **args, prediction=0.8, delivered_reply_id="sent")
        await _event(brain, FIRST, "declined")
        with pytest.raises(ExpectationConflict):
            await brain.open_expectation(
                FIRST, expectation_id="stale", key="another", source_event_id="declined", delivered_reply_id="sent"
            )
        observation = dict(expectation_id="help", outcome_event_id="declined")
        results = await asyncio.gather(
            *(brain.resolve_expectation(FIRST, **observation, outcome="did_not_occur") for _ in range(4))
        )
        assert sum(result["applied"] for result in results) == 1
        await _event(brain, FIRST, "later")
        assert not (await brain.resolve_expectation(FIRST, **observation, outcome="did_not_occur"))["applied"]
        with pytest.raises(ExpectationConflict):
            await brain.resolve_expectation(FIRST, **observation, outcome="occurred")
        state = await brain.expectations(FIRST)
        assert state["beliefs"]["offered_help"] == {"positive": 0, "negative": 1, "probability": 1 / 3}
        assert len(state["history"]) == 1
        assert state["history"][0]["delivered_reply_id"] == "sent"
        assert state["history"][0]["prediction_error"] == -0.8
    finally:
        await brain.shutdown()


async def test_failed_ingest_cannot_resolve_a_pending_expectation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brain = await _start(tmp_path / "state.db")
    try:
        await _event(brain, FIRST, "invite")
        await brain.open_expectation(FIRST, expectation_id="shift", key=KEY, source_event_id="invite")

        async def offline(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("schedule unavailable")

        with monkeypatch.context() as m:
            m.setattr(brain.store, "upsert_proactive_schedule", offline)
            with pytest.raises(RuntimeError, match="schedule unavailable"):
                await _event(brain, FIRST, "check")
        evidence = dict(expectation_id="shift", outcome_event_id="check", outcome="occurred")
        with pytest.raises(ExpectationConflict):
            await brain.resolve_expectation(FIRST, **evidence)
        await _event(brain, FIRST, "check")
        result = await brain.resolve_expectation(FIRST, **evidence)
        assert result["beliefs"][KEY]["positive"] == 1
    finally:
        await brain.shutdown()


async def test_late_assistant_write_cannot_hide_a_newer_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brain = await _start(tmp_path / "state.db")
    try:
        await _event(brain, FIRST, "invite")
        await brain.open_expectation(FIRST, expectation_id="shift", key=KEY, source_event_id="invite")
        commit = brain.store.commit_dialogue_state

        async def interleave(scope_id: str, state: dict[str, Any], *, expected_revision: int) -> bool:
            if state.get("last_reply_id") == "late":
                await _event(brain, FIRST, "check")
            return await commit(scope_id, state, expected_revision=expected_revision)

        monkeypatch.setattr(brain.store, "commit_dialogue_state", interleave)
        result = await brain.record_assistant_reply(scope_id=FIRST, reply_id="late", reply_text="Status?")
        assert result == {"accepted": False, "reason": "stale_dialogue"}
        result = await brain.resolve_expectation(
            FIRST, expectation_id="shift", outcome_event_id="check", outcome="occurred"
        )
        assert result["beliefs"][KEY]["positive"] == 1
    finally:
        await brain.shutdown()
