"""Bounded, independent projections from one read-only relationship snapshot."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .profile import PersonaProfile
from .state_store import ProactiveScheduleRecord
from .world import WorldStateAnchor


class PreviewVariant(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1, max_length=64)
    hours_ahead: float = Field(default=0.0, ge=0, le=168)
    proactive_threshold: float | None = Field(default=None, gt=0, le=1)
    enable_slow_modes_in_decisions: bool | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if value != value.strip() or not value.isprintable():
            raise ValueError("name must be printable without surrounding whitespace")
        return value


class PreviewRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    memory_cues: list[str] | None = Field(default=None, max_length=16)
    variants: list[PreviewVariant] = Field(
        default_factory=lambda: [PreviewVariant(name="current")], min_length=1, max_length=16,
    )
    game_hour: float | None = Field(default=None, ge=0, lt=24)

    @model_validator(mode="after")
    def _names(self) -> Self:
        if len({v.name for v in self.variants}) != len(self.variants):
            raise ValueError("variant names must be unique")
        return self


@dataclass(frozen=True)
class PolicySnapshot:
    as_of: datetime
    profile: PersonaProfile
    schedule: ProactiveScheduleRecord
    affect_schedule: ProactiveScheduleRecord
    anchor: WorldStateAnchor
    dialogue: dict[str, Any] | None
    fast: dict[str, Any] | None
    modes: dict[str, dict[str, Any]]
    fired: dict[str, datetime | None]
    multiplier: float | None
    homeostasis: dict[str, Any] | None
    governor: dict[str, Any] | None
