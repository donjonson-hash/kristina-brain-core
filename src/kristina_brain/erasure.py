"""Deletion of everything stored about one scope, on request of the person behind it.

This is not the character forgetting. A character's memory is protected from being
rewritten to manipulate it: ``clear_expectations`` resets one relationship and keeps
the receipts. A person's request to delete their own data takes precedence over that
protection, so nothing keyed by their scope survives, including hashed receipts.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ScopeTable:
    """A table with rows of one scope. ``shared`` rows can also serve other people as their affect."""

    name: str
    column: str = "scope_id"
    hashed: bool = False
    shared: bool = False

    def key(self, scope_id: str) -> str:
        return hashlib.sha256(scope_id.encode("utf-8")).hexdigest() if self.hashed else scope_id


# In deletion order. The dialogue goes first: PostgreSQL writers lock its row before
# they commit memory, so a concurrent writer finishes before us or fails its revision check.
# Children precede brain_memory_sources, otherwise the cascade would hide their counts.
SCOPE_TABLES: tuple[ScopeTable, ...] = (
    ScopeTable("brain_dialogue_states"),
    ScopeTable("brain_expectation_states"),
    ScopeTable("brain_memory_interpretations"),
    ScopeTable("brain_memory_cues"),
    ScopeTable("brain_memory_sources"),
    ScopeTable("emotional_message_events", "session_sha256", hashed=True),
    ScopeTable("brain_appraisal_claims", "session_sha256", hashed=True),
    ScopeTable("organism_mode_events", "session_sha256", hashed=True),
    ScopeTable("experiment_effects"),
    ScopeTable("brain_world_anchors"),
    ScopeTable("brain_durable_intentions"),
    ScopeTable("brain_creative_artifacts"),
    ScopeTable("brain_neural_graphs"),
    ScopeTable("brain_learning_states"),
    ScopeTable("brain_proactive_contacts"),
    ScopeTable("shadow_decision_telemetry", "scope_sha256", hashed=True),
    # Read through affect_scope (or the common energy budget) while serving other people.
    ScopeTable("brain_emotional_state", shared=True),
    ScopeTable("brain_organism_modes", shared=True),
    ScopeTable("brain_governor_states", "agent_id", shared=True),
    ScopeTable("proactive_runtime_state", shared=True),
    ScopeTable("brain_scope_characters", shared=True),
    ScopeTable("brain_homeostasis_states", shared=True),
)

# Tables without a scope key. A new table must be listed here or above.
KEPT_TABLES: Mapping[str, str] = {
    "brain_characters": "character sheets are authored by the product and keyed by character_id",
}


@dataclass(frozen=True)
class ScopeErasure:
    """Deleted rows per table, and rows left in place per affect scope shared with other people."""

    deleted: Mapping[str, int]
    retained: Mapping[str, Mapping[str, int]]


@runtime_checkable
class ScopeErasureStore(Protocol):
    """Optional capability: erase one exact scope in a single transaction."""

    async def erase_scope(
        self, scope_id: str, *, affect_scopes: Iterable[str] = (), shared: bool = False,
    ) -> ScopeErasure:
        """``affect_scopes``: affects known to the caller. ``shared``: others use this scope as theirs."""
        ...
