"""An optional, read-only laboratory environment. Opening a location reveals only that location."""
from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..provenance import OpaqueId

PLACES = ("table", "drawer", "shelf")


class VirtualRoom(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    room_id: OpaqueId
    table: tuple[OpaqueId, ...] = Field(max_length=8)
    drawer: tuple[OpaqueId, ...] = Field(max_length=8)
    shelf: tuple[OpaqueId, ...] = Field(max_length=8)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        items = self.table + self.drawer + self.shelf
        if len(set(items)) != len(items):
            raise ValueError("Each object can occupy only one place")
        return self

    def inspect(self, place: str) -> tuple[str, ...]:
        if place not in PLACES:
            raise ValueError("Unknown location")
        return self.table if place == "table" else self.drawer if place == "drawer" else self.shelf
