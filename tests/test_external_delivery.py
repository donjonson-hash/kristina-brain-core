"""record_external_proactive: a message the product delivered on its own decision.

In shadow mode the legacy brain decides and sends; the engine must still learn that
a proactive message went out (cooldown, daily cap, reply outcome, credit assignment),
otherwise its decisions right after a delivery are biased.
"""

from __future__ import annotations

import dataclasses
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import Appraisal
from kristina_brain.profile import DEFAULT_KRISTINA_PROFILE

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
CORE = "kristina:core"


async def _engine(tmp_path: Path, **profile: Any) -> tuple[BrainEngine, FixedClock]:
    clock = FixedClock(NOON, "UTC")
    base: dict[str, Any] = {"timezone": "UTC", "proactive_threshold": 0.05}
    base.update(profile)
    eng = BrainEngine(
        AsyncSQLiteStateStore(tmp_path / "ext.db"),
        profile=dataclasses.replace(DEFAULT_KRISTINA_PROFILE, **base),
        clock=clock,
    )
    await eng.start()
    return eng, clock


@pytest.mark.asyncio
async def test_external_delivery_starts_the_cooldown(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        assert (await eng.heartbeat_tick("person:1"))["effective_decision"]["action"] == "message"
        rec = await eng.record_external_proactive("person:1", intention="share")
        assert rec["last_proactive_at"] == NOON.isoformat() and rec["proactive_count_24h"] == 1
        clock.advance(minutes=10)
        hb = await eng.heartbeat_tick("person:1")
        assert hb["effective_decision"]["reason"] == "cooldown"
        sched = await eng.store.get_proactive_schedule("person:1")
        assert sched.recent_intentions[-1] == "share"
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_recorded_even_when_the_engine_would_have_stayed_silent(tmp_path: Path) -> None:
    eng, _ = await _engine(tmp_path, proactive_threshold=1.0)  # the engine itself never writes
    try:
        assert (await eng.heartbeat_tick("person:1"))["effective_decision"]["action"] == "none"
        rec = await eng.record_external_proactive("person:1")
        assert rec["proactive_count_24h"] == 1
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_daily_count_accumulates_and_resets_after_24h(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        await eng.record_external_proactive("person:1")
        clock.advance(hours=3)
        assert (await eng.record_external_proactive("person:1"))["proactive_count_24h"] == 2
        clock.advance(hours=25)
        assert (await eng.record_external_proactive("person:1"))["proactive_count_24h"] == 1
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_reply_to_an_external_message_feeds_the_learning_loop(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path, adaptive_learning=True)
    try:
        await eng.record_external_proactive("person:1", affect_scope=CORE)
        clock.advance(minutes=20)
        res = await eng.ingest_message(
            scope_id="person:1",
            event_id=f"ev-{uuid.uuid4().hex[:6]}",
            user_input="как здорово, спасибо",
            explicit_appraisal=Appraisal(
                reaction="warmth", intensity=0.9, source_quote="спасибо", interest_action="keep",
                topic="", reflection="",
            ),
            affect_scope=CORE,
        )
        assert res["learning_outcome"] is not None and res["learning_outcome"]["outcome"] == "replied"
        assert res["learning_outcome"]["reward"] > 0.5
        graph = await eng.synapses.inspect_graph("person:1")
        traced = {f"{s['source_id']}->{s['target_id']}" for s in graph["synapses"] if s["eligibility_trace"] > 0.1}
        assert "inter_rapport_drive->gate_proactive_outreach" in traced  # credit assignment ran
    finally:
        await eng.shutdown()


@pytest.mark.asyncio
async def test_external_delivery_keeps_the_last_user_activity(tmp_path: Path) -> None:
    eng, clock = await _engine(tmp_path)
    try:
        await eng.ingest_message(
            scope_id="person:1", event_id="e1", user_input="привет",
            explicit_appraisal=Appraisal(
                reaction="neutral", intensity=0.0, source_quote="", interest_action="keep", topic="", reflection=""
            ),
        )
        clock.advance(hours=5)
        await eng.record_external_proactive("person:1")
        sched = await eng.store.get_proactive_schedule("person:1")
        assert sched.last_user_activity == NOON and sched.last_proactive_at == NOON + timedelta(hours=5)
    finally:
        await eng.shutdown()
