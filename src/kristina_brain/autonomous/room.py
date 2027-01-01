"""An optional, read-only laboratory environment. Opening a location reveals only that location."""
from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..provenance import OpaqueId

PLACES = ("table", "drawer", "shelf")


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    subject: OpaqueId
    text: str = Field(min_length=1, max_length=8192, repr=False)
    source_id: OpaqueId | None = Field(default=None, repr=False)
    message_id: OpaqueId | None = Field(default=None, repr=False)
    # Видимая тематическая метка предложения: доступна ядру ДО открытия содержания.
    # Связь с прежним вопросом проверяется по этой метке, без чтения текста.
    topic: str | None = Field(default=None, max_length=96)

    @model_validator(mode="after")
    def _attribution(self) -> Self:
        if (self.source_id is None) != (self.message_id is None):
            raise ValueError("A named source requires a message ID and vice versa")
        return self


class VirtualRoom(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    room_id: OpaqueId
    table: tuple[OpaqueId, ...] = Field(max_length=8)
    drawer: tuple[OpaqueId, ...] = Field(max_length=8)
    shelf: tuple[OpaqueId, ...] = Field(max_length=8)

    documents: tuple[Document, ...] = Field(default=(), max_length=24, repr=False, exclude=True)

    def read(self, subject: str) -> str | None:
        return next((doc.text for doc in self.documents if doc.subject == subject), None)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        items = self.table + self.drawer + self.shelf
        if len(set(items)) != len(items):
            raise ValueError("Each object can occupy only one place")
        subjects = {doc.subject for doc in self.documents}
        if len(subjects) != len(self.documents) or not subjects.issubset(items):
            raise ValueError("Each document needs a unique, present subject")
        return self

    def inspect(self, place: str) -> tuple[str, ...]:
        if place not in PLACES:
            raise ValueError("Unknown location")
        return self.table if place == "table" else self.drawer if place == "drawer" else self.shelf
