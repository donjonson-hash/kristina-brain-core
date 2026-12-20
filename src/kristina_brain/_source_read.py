"""Freshness checks for source reads that span host-side text resolution."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .engine import BrainEngine


async def dialogue_turn(brain: BrainEngine, scope: str) -> int:
    return int((await brain.store.get_dialogue_state(scope) or {}).get("revision", 0))


async def current_source_read(brain: BrainEngine, scope: str, revision: int, turn: int | None) -> bool:
    # An accepted dialogue turn can precede its source registration. Conversely,
    # a withdrawal can advance memory without changing the dialogue at all.
    if turn is None or not (await brain.profile_for(scope)).memory_routing:
        return False
    state = await brain.store.get_expectation_state(scope) or {}
    return bool(state.get("rev", 0) == revision and await dialogue_turn(brain, scope) == turn)
