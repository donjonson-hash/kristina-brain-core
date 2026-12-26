"""B.5 PR 1: атомарный слот проактивной отправки и ранняя идемпотентность ingest.

Обязательный контракт (ревью B.5):
- asyncio.gather из 10 параллельных heartbeat_tick(commit_proactive_send=True)
  возвращает ровно 1 "message" и proactive_count_24h == 1 (SQLite и PG16);
- параллельные ingest_message с одним (scope_id, event_id): ровно 1 применение,
  0 повторных LLM-вызовов, импульс создаётся только победителем (pulse_seq
  не двигают дубли), 0 повторного расхода энергии PersonEnergyBudget.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kristina_brain import (
    AsyncSQLiteStateStore,
    BigFiveTraits,
    BrainEngine,
    FixedClock,
    PersonaProfile,
    create_state_store,
)


class CountingLLM:
    """Детерминированный стаб LLMProvider со счётчиком вызовов."""

    def __init__(self, canned_json: str) -> None:
        self.canned_json = canned_json
        self.calls = 0

    async def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 800,
        timeout: float | None = None,
        json_mode: bool = False,
    ) -> str:
        self.calls += 1
        return self.canned_json

    async def aclose(self) -> None:
        return None


class FlakyLLM(CountingLLM):
    """Первый вызов complete() падает (сбой в appraiser), далее работает."""

    async def complete(self, *args: Any, **kwargs: Any) -> str:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("LLM backend crashed")
        return self.canned_json


class HangThenOKLLM(CountingLLM):
    """Первый вызов complete() висит до отмены задачи, далее работает."""

    async def complete(self, *args: Any, **kwargs: Any) -> str:
        self.calls += 1
        if self.calls == 1:
            await asyncio.Event().wait()  # висим до task.cancel()
        return self.canned_json


APPRAISAL_JSON = json.dumps(
    {
        "reaction": "curiosity",
        "intensity": 0.6,
        "source_quote": "привет",
        "interest_action": "keep",
        "topic": "t",
        "reflection": "r",
    }
)


def _profile() -> PersonaProfile:
    return PersonaProfile(
        persona_id="tutor_jp",
        display_name="Sensei",
        timezone="Asia/Tokyo",
        locale_city_label="Токио",
        night_hours=(23, 7),
        traits=BigFiveTraits(extraversion=0.9, openness=0.9, neuroticism=0.1),
        proactive_threshold=0.45,
        proactive_cooldown_seconds=7200,
        enable_slow_modes_in_decisions=False,
    )


async def _assert_proactive_single_winner(case: unittest.TestCase, store: Any) -> None:
    """10 параллельных тиков с commit_proactive_send -> ровно 1 сообщение."""
    scope = f"student-{uuid.uuid4().hex[:12]}"
    clock = FixedClock(datetime(2026, 11, 21, 5, 0, tzinfo=UTC), "Asia/Tokyo")
    engine = BrainEngine(store, profile=_profile(), clock=clock)
    await engine.start()
    try:
        # Supply the same independent impulse to every contender.
        await engine.apply_experience(scope_id=scope, reaction="curiosity")
        ticks = await asyncio.gather(
            *[
                engine.heartbeat_tick(scope, commit_proactive_send=True)
                for _ in range(10)
            ]
        )
        actions = [t["effective_decision"]["action"] for t in ticks]
        case.assertEqual(actions.count("message"), 1, actions)
        schedule = await store.get_proactive_schedule(scope)
        case.assertEqual(schedule.proactive_count_24h, 1)
        # проигравшие детерминированно деградируют в кулдаун
        for tick in ticks:
            if tick["effective_decision"]["action"] != "message":
                case.assertEqual(tick["effective_decision"]["reason"], "cooldown")
    finally:
        await engine.shutdown()


async def _assert_ingest_early_idempotency(case: unittest.TestCase, store: Any) -> None:
    """10 параллельных доставок одного события -> 1 применение, 0 повторов LLM."""
    scope = f"chat-{uuid.uuid4().hex[:12]}"
    event = f"msg-{uuid.uuid4().hex[:12]}"
    clock = FixedClock(datetime(2026, 11, 21, 12, 0, tzinfo=UTC), "UTC")
    llm = CountingLLM(APPRAISAL_JSON)
    engine = BrainEngine(store, llm=llm, clock=clock)
    await engine.start()
    try:
        # шпионы: энергия PersonEnergyBudget крутится только через gate/record,
        # импульсы — только через propagate_stimuli
        gate = {"prepare": 0, "record": 0, "pulse": 0}
        orig_prepare = engine.homeostasis.prepare_ingest_gate
        orig_record = engine.homeostasis.record_ingest_step
        orig_pulse = engine.synapses.propagate_stimuli

        async def counting_prepare(scope_id: str) -> Any:
            gate["prepare"] += 1
            return await orig_prepare(scope_id)

        async def counting_record(*args: Any, **kwargs: Any) -> Any:
            gate["record"] += 1
            return await orig_record(*args, **kwargs)

        async def counting_pulse(*args: Any, **kwargs: Any) -> Any:
            gate["pulse"] += 1
            return await orig_pulse(*args, **kwargs)

        engine.homeostasis.prepare_ingest_gate = counting_prepare  # type: ignore[method-assign]
        engine.homeostasis.record_ingest_step = counting_record  # type: ignore[method-assign]
        engine.synapses.propagate_stimuli = counting_pulse  # type: ignore[method-assign]

        results = await asyncio.gather(
            *[
                engine.ingest_message(
                    scope_id=scope,
                    event_id=event,
                    user_input="Всё сломалось!",
                )
                for _ in range(10)
            ]
        )
        winners = [r for r in results if r["event_applied"]]
        duplicates = [r for r in results if r.get("duplicate")]
        case.assertEqual(len(winners), 1, [r["event_applied"] for r in results])
        case.assertEqual(len(duplicates), 9)
        case.assertEqual(llm.calls, 1, "LLM должен быть вызван ровно один раз")
        case.assertEqual(gate["prepare"], 1)
        case.assertEqual(gate["record"], 1)
        case.assertEqual(gate["pulse"], 1, "импульс создаёт только победитель")
        case.assertTrue(winners[0]["neural_pulse"] is not None)
        for dup in duplicates:
            case.assertIsNone(dup["neural_pulse"])
            case.assertEqual(dup["mode_event_applied"], False)
            case.assertTrue(dup["fast_state"]["state"])

        # повторная доставка после гонки — по-прежнему no-op без LLM и энергии
        replay = await engine.ingest_message(
            scope_id=scope,
            event_id=event,
            user_input="Всё сломалось!",
        )
        case.assertTrue(replay["duplicate"])
        case.assertEqual(llm.calls, 1)
        case.assertEqual(gate["prepare"], 1)
        case.assertEqual(gate["pulse"], 1)

        # несовпадение input_sha256 при том же event_id — ValueError и без LLM
        with case.assertRaises(ValueError):
            await engine.ingest_message(
                scope_id=scope,
                event_id=event,
                user_input="Подделанный другой текст!",
            )
        case.assertEqual(llm.calls, 1)
    finally:
        await engine.shutdown()


async def _assert_failed_attempt_releases_reservation(
    case: unittest.TestCase, store: Any
) -> None:
    """Сбой после брони не блокирует легитимный ретрай (ревью PR #10)."""
    scope = f"retry-{uuid.uuid4().hex[:12]}"
    event = f"msg-{uuid.uuid4().hex[:12]}"
    clock = FixedClock(datetime(2026, 11, 21, 12, 0, tzinfo=UTC), "UTC")
    llm = FlakyLLM(APPRAISAL_JSON)
    engine = BrainEngine(store, llm=llm, clock=clock)
    await engine.start()
    try:
        with case.assertRaises(RuntimeError):
            await engine.ingest_message(
                scope_id=scope, event_id=event, user_input="Срочно!"
            )
        # бронь откачена: ретрай с тем же event_id проходит целиком,
        # а не отбивается duplicate=True
        retry = await engine.ingest_message(
            scope_id=scope, event_id=event, user_input="Срочно!"
        )
        case.assertFalse(retry.get("duplicate"), retry)
        case.assertTrue(retry["event_applied"])
        case.assertEqual(llm.calls, 2, "ретрай должен получить свой LLM-вызов")
    finally:
        await engine.shutdown()


async def _assert_cancel_releases_reservation(
    case: unittest.TestCase, store: Any
) -> None:
    """CancelledError во время LLM тоже снимает бронь события (B.5.2)."""
    scope = f"cancel-{uuid.uuid4().hex[:12]}"
    event = f"msg-{uuid.uuid4().hex[:12]}"
    clock = FixedClock(datetime(2026, 11, 21, 12, 0, tzinfo=UTC), "UTC")
    llm = HangThenOKLLM(APPRAISAL_JSON)
    engine = BrainEngine(store, llm=llm, clock=clock)
    await engine.start()
    try:
        task = asyncio.create_task(
            engine.ingest_message(scope_id=scope, event_id=event, user_input="Срочно!")
        )
        for _ in range(200):
            if llm.calls >= 1:
                break
            await asyncio.sleep(0.01)
        case.assertEqual(llm.calls, 1, "задача должна зависнуть в LLM")
        task.cancel()
        with case.assertRaises(asyncio.CancelledError):
            await task
        # бронь снята: ретрай проходит, а не отбивается duplicate=True
        retry = await engine.ingest_message(
            scope_id=scope, event_id=event, user_input="Срочно!"
        )
        case.assertFalse(retry.get("duplicate"), retry)
        case.assertTrue(retry["event_applied"])
    finally:
        await engine.shutdown()


class V152ConcurrencySQLiteTest(unittest.IsolatedAsyncioTestCase):
    async def test_proactive_slot_single_winner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            await _assert_proactive_single_winner(self, AsyncSQLiteStateStore(Path(tmp) / "s.db"))

    async def test_ingest_early_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            await _assert_ingest_early_idempotency(self, AsyncSQLiteStateStore(Path(tmp) / "s.db"))

    async def test_failed_attempt_releases_reservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            await _assert_failed_attempt_releases_reservation(
                self, AsyncSQLiteStateStore(Path(tmp) / "s.db")
            )

    async def test_cancel_releases_reservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            await _assert_cancel_releases_reservation(
                self, AsyncSQLiteStateStore(Path(tmp) / "s.db")
            )


@unittest.skipUnless(os.getenv("TEST_DATABASE_URL"), "TEST_DATABASE_URL not set — PG runs in CI")
class V152ConcurrencyPostgresTest(unittest.IsolatedAsyncioTestCase):
    async def test_proactive_slot_single_winner(self) -> None:
        store = create_state_store(os.environ["TEST_DATABASE_URL"])
        await _assert_proactive_single_winner(self, store)

    async def test_ingest_early_idempotency(self) -> None:
        store = create_state_store(os.environ["TEST_DATABASE_URL"])
        await _assert_ingest_early_idempotency(self, store)

    async def test_failed_attempt_releases_reservation(self) -> None:
        store = create_state_store(os.environ["TEST_DATABASE_URL"])
        await _assert_failed_attempt_releases_reservation(self, store)

    async def test_cancel_releases_reservation(self) -> None:
        store = create_state_store(os.environ["TEST_DATABASE_URL"])
        await _assert_cancel_releases_reservation(self, store)


if __name__ == "__main__":
    unittest.main()
