"""Offline comparison of annotated choices. A changed plan alone supplies no self-report."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from .expectations import _validate_ids
from .private_revisit import NoteKey

Change = Literal["same", "switch", "mixed", "unknown"]


@dataclass(frozen=True, slots=True)
class Position:
    """Alternatives named by the observer for a single topic. None means unknown."""

    choices: frozenset[str] | None

    def __post_init__(self) -> None:
        if self.choices is not None and (
            not isinstance(self.choices, frozenset) or not self.choices
            or any(type(x) is not str or not x or x.strip() != x for x in self.choices)
        ):
            raise ValueError("expected explicit alternatives or missing evidence")


@dataclass(frozen=True, slots=True)
class Markers:
    """Explicit annotations of the later answer, never inferred from a score."""

    compares: bool | None
    asks_why: bool | None
    explains: bool | None
    prompted: bool | None

    def __post_init__(self) -> None:
        if any(x is not None and type(x) is not bool
               for x in (self.compares, self.asks_why, self.explains, self.prompted)):
            raise ValueError("expected true, false or missing evidence")


@dataclass(frozen=True, slots=True)
class Comparison:
    before: Position
    after: Position
    markers: Markers

    @property
    def change(self) -> Change:
        previous, current = self.before.choices, self.after.choices
        if previous is None or current is None:
            return "unknown"
        if len(previous) != 1 or len(current) != 1:
            return "mixed"
        return "same" if previous == current else "switch"

    @property
    def unprompted_comparison(self) -> bool | None:
        if self.change in ("mixed", "unknown") or self.markers.prompted is None or self.markers.compares is None:
            return None
        return self.change == "switch" and not self.markers.prompted and self.markers.compares

    @property
    def unprompted_inquiry(self) -> bool | None:
        observed = self.unprompted_comparison
        if observed is not True:
            return observed
        return self.markers.asks_why


@dataclass(frozen=True, slots=True)
class DatedPosition:
    source: NoteKey
    topic: str
    at: datetime
    position: Position

    def __post_init__(self) -> None:
        _validate_ids(topic=self.topic)
        if not isinstance(self.source, NoteKey) or not isinstance(self.position, Position):
            raise ValueError("expected an annotated source")
        if not isinstance(self.at, datetime) or self.at.utcoffset() is None:
            raise ValueError("expected an aware timestamp")
        object.__setattr__(self, "at", self.at.astimezone(UTC))


def compare_notes(old: DatedPosition, new: DatedPosition, markers: Markers) -> Comparison:
    """Compare a pair already annotated by the host, without opening or overwriting notes."""
    if (old.source.ids[:3] != new.source.ids[:3] or old.source.source == new.source.source
            or old.topic != new.topic or old.at >= new.at):
        raise ValueError("expected ordered, distinct sources for one owner, scope and topic")
    return Comparison(old.position, new.position, markers)
