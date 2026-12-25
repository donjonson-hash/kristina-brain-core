"""Private coexisting feelings and motives. No motor, public meaning or closure rule."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from itertools import groupby
from typing import Literal

from .affect_shadow import Episode, _key, _unit

VERSION = "ambivalence-1"


@dataclass(frozen=True, slots=True)
class Pair:
    """Independent intensities. Missing evidence differs from a measured zero."""

    first: float | None = None
    second: float | None = None

    def __post_init__(self) -> None:
        for value in (self.first, self.second):
            if value is not None:
                _unit(value)

    @property
    def overlap(self) -> float | None:
        if self.first is None or self.second is None:
            return None
        return min(self.first, self.second)


@dataclass(frozen=True, slots=True)
class Topic:
    scope: str
    observer: str
    recipient: str
    name: str
    cause: str | None = None

    def __post_init__(self) -> None:
        for key in (self.scope, self.observer, self.recipient, self.name):
            _key(key)
        if self.cause is not None:
            _key(self.cause)
        if self.observer == self.recipient:
            raise ValueError("expected a distinct recipient")


@dataclass(frozen=True, slots=True)
class Report:
    """The same episode supplies feelings. Motives require independent, explicit reports."""

    topic: Topic
    episode: Episode = field(repr=False)
    contact_distance: Pair = field(default=Pair(), repr=False)
    share_privacy: Pair = field(default=Pair(), repr=False)

    def __post_init__(self) -> None:
        if type(self.topic) is not Topic or type(self.episode) is not Episode or self.topic.scope != self.episode.scope:
            raise ValueError("unrelated episode")
        if type(self.contact_distance) is not Pair or type(self.share_privacy) is not Pair:
            raise ValueError("expected independent typed pairs")

    def feelings(self) -> Pair:
        # Read before the shared synaptic budget. Two strong feelings need not sum to one.
        levels: dict[str, float] = {}
        for part in self.episode.parts:
            if (
                part.experiencer != self.topic.observer
                or part.focus != self.topic.recipient
                or part.cause != self.topic.cause
                or part.intensity is None
                or not part.confidence
            ):
                continue
            name = (part.raw or "").lower()
            if name not in ("warmth", "wariness"):
                continue
            value = part.intensity * part.confidence
            if levels.setdefault(name, value) != value:
                raise ValueError("conflicting readings of one feeling")
        return Pair(levels.get("warmth"), levels.get("wariness"))


@dataclass(frozen=True, slots=True)
class Joint:
    """A complete observation, never assembled from different events."""

    event_id: str
    at: datetime
    levels: Pair
    opened_at: datetime | None


@dataclass(frozen=True, slots=True)
class Channel:
    current: Pair
    last_complete: Joint | None

    @property
    def status(self) -> Literal["coexisting", "not_joint", "partial", "retained", "unknown"]:
        overlap = self.current.overlap
        if overlap is not None:
            return "coexisting" if overlap > 0 else "not_joint"
        if self.current != Pair():
            return "partial"
        return "retained" if self.last_complete is not None else "unknown"


@dataclass(frozen=True, slots=True)
class Snapshot:
    topic: Topic
    event_id: str
    at: datetime
    warmth_wariness: Channel
    contact_distance: Channel
    share_privacy: Channel


def _snapshots(reports: Iterable[Report]) -> dict[str, Snapshot]:
    """One validated replay ledger. Commit concurrent updates only after the whole instant."""
    history: dict[tuple[Topic, str], Joint] = {}
    result: dict[str, Snapshot] = {}
    ordered = sorted(reports, key=lambda row: (row.episode.at, row.episode.event_id))
    for at, batch in groupby(ordered, key=lambda row: row.episode.at):
        updates: dict[tuple[Topic, str], Joint] = {}
        for row in batch:
            event_id = row.episode.event_id
            channels = []
            for name, pair in (
                ("warmth_wariness", row.feelings()),
                ("contact_distance", row.contact_distance),
                ("share_privacy", row.share_privacy),
            ):
                key = row.topic, name
                last = history.get(key)
                if pair.overlap is not None:
                    # The open record is a continuity marker, not a claim about unobserved time.
                    opened = (last.opened_at if last else None) or at
                    last = Joint(event_id, at, pair, opened if pair.overlap > 0 else None)
                    if updates.setdefault(key, last).levels != pair:
                        raise ValueError("conflicting simultaneous observations for one topic")
                channels.append(Channel(pair, last))
            result[event_id] = Snapshot(row.topic, event_id, at, *channels)
        history.update(updates)
    return result
