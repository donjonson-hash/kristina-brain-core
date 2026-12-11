"""Unified brake interface -- step 1 increment 1 (ADR-0008).

Types + seam + the first brake (homeostasis) behind the interface, with a
regression test that the homeostasis verdict faithfully represents the engine's
existing hold_reason (behavior-preserving).
"""

from __future__ import annotations

import dataclasses
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from persona_fixtures import KRISTINA_FIXTURE

from kristina_brain import AsyncSQLiteStateStore, BrainEngine, FixedClock
from kristina_brain.dialogue import dialogue_proactive_block_reason
from kristina_brain.governor import (
    BrakeCode,
    BrakeLevel,
    BrakeVerdict,
    DialogueBrake,
    GateBrake,
    HomeostasisBrake,
    collect_brakes,
)

NOON = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
ENGINE = dataclasses.replace(KRISTINA_FIXTURE, timezone="UTC")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# 1. Homeostasis brake mapping (behavior-preserving: detail == hold_reason)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hold_reason", "fired", "level"),
    [
        ("homeostatic_torpor", True, BrakeLevel.RED),
        ("homeostatic_biorobot", True, BrakeLevel.RED),
        ("gaba_brake", True, BrakeLevel.AMBER),
        (None, False, BrakeLevel.GREEN),
    ],
)
def test_homeostasis_brake_mapping(hold_reason: str | None, fired: bool, level: BrakeLevel) -> None:
    verdict = HomeostasisBrake(hold_reason).evaluate()
    assert verdict.fired is fired
    assert verdict.level is level
    assert verdict.code is BrakeCode.HOMEOSTATIC
    assert verdict.source == "homeostasis"
    assert verdict.detail == hold_reason  # the engine's decision string is preserved verbatim


def test_homeostasis_brake_carries_gaba_value() -> None:
    verdict = HomeostasisBrake("gaba_brake", gaba=0.62).evaluate()
    assert verdict.value == 0.62


# ---------------------------------------------------------------------------
# 2. collect_brakes: dominant level, active subset, empty
# ---------------------------------------------------------------------------


def test_collect_brakes_dominant_level_is_most_constraining() -> None:
    verdicts = [
        BrakeVerdict("a", True, BrakeCode.HOMEOSTATIC, BrakeLevel.AMBER),
        BrakeVerdict("b", True, BrakeCode.DIALOGUE, BrakeLevel.RED),
        BrakeVerdict("c", False, BrakeCode.GATE, BrakeLevel.GREEN),
    ]
    summary = collect_brakes(verdicts)
    assert summary.dominant_level is BrakeLevel.RED
    assert [v.source for v in summary.active] == ["a", "b"]


def test_collect_brakes_all_green_when_none_fired() -> None:
    summary = collect_brakes([BrakeVerdict("a", False, BrakeCode.GATE, BrakeLevel.GREEN)])
    assert summary.dominant_level is BrakeLevel.GREEN
    assert summary.active == ()


def test_collect_brakes_empty_is_green() -> None:
    summary = collect_brakes([])
    assert summary.dominant_level is BrakeLevel.GREEN
    assert summary.verdicts == ()
    assert summary.active == ()
    assert _HEX64.match(summary.receipt_sha256)


def test_collect_brakes_receipt_deterministic() -> None:
    def build() -> Any:
        return collect_brakes([HomeostasisBrake("gaba_brake").evaluate()])

    assert build().receipt_sha256 == build().receipt_sha256


# ---------------------------------------------------------------------------
# 3. Regression: the verdict matches the engine's real hold_reason
# ---------------------------------------------------------------------------


async def test_homeostasis_brake_matches_engine_behavior(tmp_path: Path) -> None:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "brk.db"), profile=ENGINE, clock=FixedClock(NOON, "UTC"))
    await eng.start()
    try:
        result = await eng.heartbeat_tick("brk:hb")
    finally:
        await eng.shutdown()
    hold_reason = result["homeostatic_drive"].get("hold_reason")
    verdict = HomeostasisBrake(hold_reason).evaluate()
    assert verdict.fired is (hold_reason is not None)
    assert verdict.detail == hold_reason


# ---------------------------------------------------------------------------
# 4. Dialogue brake (second brake behind the seam)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("block_reason", "fired", "level"),
    [
        ("user_requested_space", True, BrakeLevel.RED),
        ("awaiting_user_turn", True, BrakeLevel.AMBER),
        ("awaiting_answer", True, BrakeLevel.AMBER),
        (None, False, BrakeLevel.GREEN),
    ],
)
def test_dialogue_brake_mapping(block_reason: str | None, fired: bool, level: BrakeLevel) -> None:
    verdict = DialogueBrake(block_reason).evaluate()
    assert verdict.fired is fired
    assert verdict.level is level
    assert verdict.code is BrakeCode.DIALOGUE
    assert verdict.detail == block_reason


@pytest.mark.parametrize(
    ("state", "expected_block"),
    [
        ({"pause_until": (NOON + timedelta(hours=1)).isoformat()}, "user_requested_space"),
        ({"proactive_since_user": 1}, "awaiting_user_turn"),
        (
            {"pending_question": {"status": "open", "asked_at": NOON.isoformat()}, "last_user_at": None},
            "awaiting_answer",
        ),
        ({}, None),
        (None, None),
    ],
)
def test_dialogue_brake_matches_block_reason_function(state: Any, expected_block: str | None) -> None:
    block = dialogue_proactive_block_reason(state, NOON)
    assert block == expected_block
    verdict = DialogueBrake(block).evaluate()
    assert verdict.fired is (block is not None)
    assert verdict.detail == block


# ---------------------------------------------------------------------------
# 5. Gate brake (third brake behind the seam: LIF urgent-gate hold)
# ---------------------------------------------------------------------------


def test_gate_brake_mapping() -> None:
    active = GateBrake(True).evaluate()
    assert active.fired is True
    assert active.level is BrakeLevel.AMBER
    assert active.code is BrakeCode.GATE
    assert active.detail == "urgent_escalation_hold"
    idle = GateBrake(False).evaluate()
    assert idle.fired is False
    assert idle.level is BrakeLevel.GREEN
    assert idle.detail is None


async def test_gate_brake_matches_engine_gate(tmp_path: Path) -> None:
    eng = BrainEngine(AsyncSQLiteStateStore(tmp_path / "gat.db"), profile=ENGINE, clock=FixedClock(NOON, "UTC"))
    await eng.start()
    try:
        result = await eng.heartbeat_tick("gate:hb")
    finally:
        await eng.shutdown()
    urgent_hold = bool(result["neural_gates"].get("urgent_hold", False))
    verdict = GateBrake(urgent_hold).evaluate()
    assert verdict.fired is urgent_hold