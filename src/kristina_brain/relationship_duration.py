"""Timing of separate observed changes within one relationship, never across vignettes."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from .affect_shadow import Episode
from .disclosure import group_windows
from .relationship_choice import Choice
from .relationship_impact import Reading


@dataclass(frozen=True, slots=True)
class Visit:
    """An assessment and topic decisions made in the same episode."""

    episode: Episode
    choice: Choice
    reading: Reading
    origin: str | None = None  # None only for the pre-event reference

    def __post_init__(self) -> None:
        if not isinstance(self.episode, Episode) or not isinstance(self.choice, Choice):
            raise ValueError("expected a dated choice")
        if not isinstance(self.reading, Reading):
            raise ValueError("expected a reading")
        if (self.episode.scope, self.episode.event_id) != (self.choice.scope, self.choice.event_id):
            raise ValueError("unrelated observation")

    @property
    def restricted(self) -> bool | None:
        """A direct private share breaks the restriction even without a public choice."""
        private, = group_windows((self.choice.private,))
        if self.choice.contact is not False and not private.errors and private.status == "shared":
            return False
        return True if self.choice.boundary is True else None


@dataclass(frozen=True, slots=True)
class Run:
    """Last observed state and times. A gap between visits is never filled in."""

    changed: bool | None = None
    previous_opposite: datetime | None = None
    first: datetime | None = None
    confirmed: datetime | None = None
    last: datetime | None = None

    def observe(self, changed: bool | None, at: datetime, spacing: timedelta) -> Run:
        if changed is None:
            return self
        if self.changed != changed or self.first is None:
            return Run(changed, self.last, at, None, at)
        confirmation = self.confirmed
        if confirmation is None and at - self.first >= spacing:
            confirmation = at
        return Run(changed, self.previous_opposite, self.first, confirmation, at)


@dataclass(frozen=True, slots=True)
class FollowUp:
    burden: Run
    boundary: Run
    joint_visits: tuple[datetime, ...]
    observations: int


def follow_up(
    reference: Visit, event: Episode, visits: Iterable[Visit], *, tolerance: int, spacing: timedelta
) -> FollowUp:
    """Compare a single annotated episode with its pre-event reference.

    A joint visit requires two low readings after elevation, an earlier observed
    restriction that predates the first low, and current evidence on both axes.
    Use a new event for a subsequent rupture or repair intervention.
    """
    if type(tolerance) is not int or not 0 <= tolerance <= 10:
        raise ValueError("expected an integer tolerance in [0, 10]")
    if not isinstance(spacing, timedelta) or spacing <= timedelta(0):
        raise ValueError("expected positive confirmation spacing")
    if (reference.origin is not None or reference.episode.scope != event.scope
            or reference.episode.at >= event.at or reference.episode.event_id == event.event_id):
        raise ValueError("invalid pre-event reference")
    seen: dict[str, Visit] = {}
    for visit in visits:
        check = visit.episode
        if (visit.origin != event.event_id or check.scope != event.scope or check.at <= event.at
                or check.event_id in (reference.episode.event_id, event.event_id)
                or visit.choice.recipient != reference.choice.recipient):
            raise ValueError("mixed origins, relationships or periods")
        if seen.setdefault(check.event_id, visit) != visit:
            raise ValueError("conflicting observations")
    burden = Run()
    boundary = Run()
    joint: list[datetime] = []
    baseline = reference.reading.burden
    open_before = reference.restricted is False
    last = event.at
    for visit in sorted(seen.values(), key=lambda row: row.episode.at):
        at = visit.episode.at
        if at == last:
            raise ValueError("ambiguous order at the same timestamp")
        last = at
        value = visit.reading.burden
        high = None if value is None or baseline is None else value > baseline + tolerance
        restricted = visit.restricted if open_before else None
        burden = burden.observe(high, at, spacing)
        boundary = boundary.observe(restricted, at, spacing)
        if (high is False and burden.previous_opposite is not None and burden.confirmed is not None
                and restricted is True and boundary.confirmed is not None
                and boundary.first is not None and burden.first is not None and boundary.first < burden.first):
            joint.append(at)
    return FollowUp(burden, boundary, tuple(joint), len(seen))
