"""One soul, many relationships: affect_scope shares emotions and modes across people.

Emotions and the 12 slow modes live in one affect scope (e.g. ``kristina:core``);
the proactive schedule, world anchor, dialogue, synapses and learning stay per person.
"""

from __future__ import annotations

import asyncio
import dataclasses
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import Appraisal
from kristina_brain.profile import DEFAULT_KRISTINA_PROFILE

CORE = "kristina:core"
NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
NIGHT = datetime(2026, 12, 1, 23, 30, tzinfo=UTC)


async def _engine(tmp_path: Path, at: datetime = NOON, **profile: Any) -> tuple[BrainEngine, FixedClock]:
    clock = FixedClock(at, "UTC")
    base: dict[str, Any] = {"timezone": "UTC", "proactive_threshold": 0.05}
    base.update(profile)
    eng = BrainEngine(
        AsyncSQLiteStateStore(tmp_path / "soul.db"),
        profile=dataclasses.replace(DEFAULT_KRISTINA_PROFILE, **base),
        clock=clock,
    )
    await eng.start()
    return eng, clock


def _appraisal(reaction: str, intensity: float) -> Appraisal:
    return Appraisal(
        reaction=reaction, intensity=intensity, source_quote="x", interest_action="keep", topic="t", reflection=""
    )


async def _say(
    eng: BrainEngine, person: str, reaction: str, intensity: float = 0.9, event_id: str | None = None
) -> dict[str, Any]:
    return await eng.ingest_message(
        scope_id=person,
        event_id=event_id or f"ev-{uuid.uuid4().hex[:8]}",
        user_input="сообщение",
        explicit_appraisal=_appraisal(reaction, intensity),
        affect_scope=CORE,
    )


@pytest.mark.asyncio
async def test_emotions_are_shared_across_people(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        before = (await eng.emotions.get_emotional_state(CORE))["state"]["irritation"]
        res = await _say(eng, "person:1", "frustration", 0.95)
        assert res["event_applied"] is True
        core = (await eng.emotions.get_emotional_state(CORE))["state"]
        assert core["irritation"] > before
        hb = await eng.heartbeat_tick("person:2", affect_scope=CORE)
        assert hb["fast_state_for_llm"]  # B's heartbeat sees the same soul
        assert (await eng.emotions.get_emotional_state(CORE))["state"]["irritation"] == pytest.approx(
            core["irritation"], abs=0.02
        )
        # person scopes hold no emotional state of their own
        assert await eng.store.load_fast_state("person:1") is None
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_modes_are_shared_and_person_scopes_stay_clean(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        res = await _say(eng, "person:1", "warmth", 0.9)
        assert res["mode_event_applied"] is True
        assert res["dominant_modes"]
        assert await eng.store.load_modes("person:1") == {}
        assert await eng.store.load_modes(CORE) != {}
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_schedules_stay_per_person(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await _say(eng, "person:1", "warmth")
        a = await eng.store.get_proactive_schedule("person:1")
        b = await eng.store.get_proactive_schedule("person:2")
        assert a.last_user_activity == NOON and b.last_user_activity is None
        sent = await eng.heartbeat_tick("person:2", commit_proactive_send=True, affect_scope=CORE)
        assert sent["effective_decision"]["action"] == "message"
        assert (await eng.store.get_proactive_schedule("person:1")).last_proactive_at is None
        assert (await eng.store.get_proactive_schedule("person:2")).last_proactive_at == NOON
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_replay_does_not_apply_twice_but_same_id_from_two_people_does(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        first = await _say(eng, "person:1", "warmth", event_id="msg-1")
        replay = await _say(eng, "person:1", "warmth", event_id="msg-1")
        other = await _say(eng, "person:2", "warmth", event_id="msg-1")
        assert first["event_applied"] is True
        assert replay["event_applied"] is False and replay["duplicate"] is True
        assert other["event_applied"] is True
        assert replay["fast_state"]["scope_id"] == CORE  # a replay reports the soul, not an empty person state
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_loneliness_follows_the_last_contact_with_anyone(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        await _say(eng, "person:1", "neutral", 0.3)
        clock.advance(hours=6)
        await _say(eng, "person:2", "neutral", 0.3)  # someone talked just now
        lonely_before = (await eng.emotions.get_emotional_state(CORE))["state"]["loneliness"]
        clock.advance(minutes=30)
        await eng.heartbeat_tick("person:1", affect_scope=CORE)  # person:1 silent for 6.5 h
        lonely_after = (await eng.emotions.get_emotional_state(CORE))["state"]["loneliness"]
        assert lonely_after <= lonely_before + 0.01
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_many_people_ticking_every_minute_do_not_burn_the_soul(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path, at=NIGHT)
    try:
        people = [f"person:{i}" for i in range(3)]
        for _ in range(180):
            clock.advance(minutes=1)
            for p in people:
                await eng.heartbeat_tick(p, affect_scope=CORE)
        state = (await eng.emotions.get_emotional_state(CORE))["state"]
        assert state["energy"] > 0.3
        assert state["creativity"] < 0.95
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_person_sleep_learns_synapses_but_leaves_the_soul_alone(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        await _say(eng, "person:1", "warmth", 0.9)
        modes_before = await eng.store.load_modes(CORE)
        rep = await eng.run_sleep_consolidation("person:1", reward_signal=0.8, affect_scope=CORE)
        assert rep["synapses_adjusted"] > 0
        assert rep["modes_drifted"] == 0 and rep["dream_seed"] is None
        assert await eng.store.load_modes(CORE) == modes_before
        soul = await eng.run_sleep_consolidation(CORE)
        assert soul["synapses_adjusted"] == 0
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_auto_sleep_with_affect_scope_is_person_level(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path, at=NIGHT, adaptive_learning=True)
    try:
        await eng.modes.project(CORE, at=NIGHT)  # the soul's modes exist before the night
        modes_before = await eng.store.load_modes(CORE)
        assert modes_before
        hb = await eng.heartbeat_tick("person:1", affect_scope=CORE)
        auto = hb["learning"]["auto_sleep"]
        assert auto is not None and auto["ran"] is True and auto["modes_drifted"] == 0
        assert await eng.store.load_modes(CORE) == modes_before
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_without_affect_scope_nothing_changes(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path)
    try:
        res = await eng.ingest_message(
            scope_id="u:1", event_id="e1", user_input="x", explicit_appraisal=_appraisal("warmth", 0.9)
        )
        assert res["event_applied"] is True
        assert await eng.store.load_fast_state("u:1") is not None
        assert await eng.store.load_fast_state(CORE) is None
    finally:
        await eng.shutdown()



async def _sequential_vs_concurrent(tmp_path: Path, n: int = 8) -> tuple[BrainEngine, BrainEngine]:
    for sub in ("seq", "par"):
        (tmp_path / sub).mkdir()
    seq_eng, _ = await _engine(tmp_path / "seq")
    par_eng, _ = await _engine(tmp_path / "par")
    for i in range(n):
        await _say(seq_eng, f"person:{i}", "frustration", 0.6)
    await asyncio.gather(*(_say(par_eng, f"person:{i}", "frustration", 0.6) for i in range(n)))
    return seq_eng, par_eng


@pytest.mark.asyncio
async def test_concurrent_messages_from_different_people_are_not_lost(tmp_path: Path) -> None:
    seq_eng, par_eng = await _sequential_vs_concurrent(tmp_path)
    try:
        sequential = (await seq_eng.emotions.get_emotional_state(CORE))["state"]
        concurrent = (await par_eng.emotions.get_emotional_state(CORE))["state"]
        assert concurrent["irritation"] == pytest.approx(sequential["irritation"], abs=1e-6)
    finally:
        await seq_eng.shutdown()
        await par_eng.shutdown()


@pytest.mark.asyncio
async def test_concurrent_mode_events_are_not_lost(tmp_path: Path) -> None:
    seq_eng, par_eng = await _sequential_vs_concurrent(tmp_path)
    try:
        sequential = await seq_eng.store.load_modes(CORE)
        concurrent = await par_eng.store.load_modes(CORE)
        for name in ("crisis_957", "withdrawal_147", "social_overload"):
            assert concurrent[name]["amplitude"] == pytest.approx(sequential[name]["amplitude"], abs=1e-6), name
    finally:
        await seq_eng.shutdown()
        await par_eng.shutdown()
