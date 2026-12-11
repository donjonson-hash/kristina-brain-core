"""Step 0 decision trace (ADR-0008): the ``governance`` block in heartbeat/ingest.

Regression-oriented: the block is purely additive (a new key), so these tests assert
it is well-formed and deterministic AND that the pre-existing result keys are still
present (behavior unchanged).
"""

from __future__ import annotations

import dataclasses
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.appraisal import Appraisal
from kristina_brain.governor import BrakeSignal, governance_trace

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
ENGINE = dataclasses.replace(KRISTINA_FIXTURE, timezone="UTC")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


async def _engine(tmp_path: Path) -> BrainEngine:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "gov.db"), profile=ENGINE, clock=FixedClock(NOON, "UTC"))
    await eng.start()
    return eng


def _neutral() -> Appraisal:
    return Appraisal(reaction="neutral", intensity=0.0, source_quote="", interest_action="keep", topic="", reflection="")


# ---------------------------------------------------------------------------
# Pure governance_trace
# ---------------------------------------------------------------------------


def test_governance_trace_shape_and_fired_subset() -> None:
    brakes = [
        BrakeSignal("homeostasis", True, reason="gaba_brake"),
        BrakeSignal("dialogue_block", False, reason=None),
        BrakeSignal("neural_gate_urgent", True, value=True),
    ]
    trace = governance_trace(surface="heartbeat", decision_reason="quiet_hours", brakes=brakes)
    assert trace["surface"] == "heartbeat"
    assert trace["decision_reason"] == "quiet_hours"
    assert len(trace["brakes"]) == 3
    fired = trace["fired"]
    assert [b["source"] for b in fired] == ["homeostasis", "neural_gate_urgent"]
    assert _HEX64.match(trace["receipt_sha256"])


def test_governance_trace_receipt_deterministic() -> None:
    def build() -> dict[str, Any]:
        return governance_trace(
            surface="ingest",
            decision_reason=None,
            brakes=[BrakeSignal("idempotency", True, reason="duplicate")],
        )

    assert build()["receipt_sha256"] == build()["receipt_sha256"]


# ---------------------------------------------------------------------------
# Engine: heartbeat_tick / ingest_message return a governance block
# ---------------------------------------------------------------------------

_HEARTBEAT_KEYS = {
    "scope_id",
    "effective_decision",
    "world_clock",
    "silence_reason",
    "shadow_comparison",
    "fast_state_for_llm",
    "mood",
    "homeostasis",
    "fatigue",
    "learning",
    "neural_gates",
    "homeostatic_drive",
}

_INGEST_KEYS = {
    "scope_id",
    "event_id",
    "event_applied",
    "mode_event_applied",
    "appraisal",
    "fast_state",
    "neural_pulse",
    "response_pacing",
    "world_anchor",
    "dialogue_state",
    "scheduled_intention_id",
    "dominant_modes",
    "homeostasis",
    "fatigue",
}


async def test_heartbeat_governance_additive(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        result = await eng.heartbeat_tick("gov:hb")
    finally:
        await eng.shutdown()
    # Regression: every pre-existing key survives.
    assert _HEARTBEAT_KEYS <= set(result)
    gov = result["governance"]
    assert gov["surface"] == "heartbeat"
    assert _HEX64.match(gov["receipt_sha256"])
    assert isinstance(gov["brakes"], list) and gov["brakes"]
    for entry in gov["brakes"]:
        assert set(entry) == {"source", "fired", "reason", "value"}


async def test_ingest_governance_additive(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        result = await eng.ingest_message(
            scope_id="gov:ingest", event_id="e1", user_input="hi", explicit_appraisal=_neutral()
        )
    finally:
        await eng.shutdown()
    assert _INGEST_KEYS <= set(result)
    gov = result["governance"]
    assert gov["surface"] == "ingest"
    assert _HEX64.match(gov["receipt_sha256"])


async def test_ingest_duplicate_governance(tmp_path: Path) -> None:
    eng = await _engine(tmp_path)
    try:
        first = await eng.ingest_message(
            scope_id="gov:dup", event_id="e1", user_input="hi", explicit_appraisal=_neutral()
        )
        second = await eng.ingest_message(
            scope_id="gov:dup", event_id="e1", user_input="hi", explicit_appraisal=_neutral()
        )
    finally:
        await eng.shutdown()
    assert second["duplicate"] is True
    assert second["governance"]["decision_reason"] == "duplicate"
    assert first["governance"]["surface"] == "ingest"


async def test_heartbeat_receipt_deterministic_across_engines(tmp_path: Path) -> None:
    async def one(db: Path) -> str:
        eng = BrainEngine(AsyncSQLiteStateStore(db), profile=ENGINE, clock=FixedClock(NOON, "UTC"))
        await eng.start()
        try:
            return (await eng.heartbeat_tick("gov:det"))["governance"]["receipt_sha256"]
        finally:
            await eng.shutdown()

    a = await one(tmp_path / "a.db")
    b = await one(tmp_path / "b.db")
    assert a == b
