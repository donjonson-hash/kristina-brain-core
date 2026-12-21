"""Joint observation of a relationship decision, independent of delivery or motive."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .affect_shadow import Assessment, Episode
from .disclosure import Observation, group_windows


@dataclass(frozen=True, slots=True)
class Choice:
    """Support means an explicit offer in a message. Continuity is a separate choice."""

    scope: str
    event_id: str
    recipient: str
    contact: bool | None
    support: bool | None
    continuity: bool | None
    private: Observation
    public: Observation

    def __post_init__(self) -> None:
        if any(type(k) is not str or not k or k != k.strip() for k in (self.scope, self.event_id, self.recipient)):
            raise ValueError("expected a scoped event and recipient")
        if any(v is not None and type(v) is not bool for v in (self.contact, self.support, self.continuity)):
            raise ValueError("expected boolean decisions or missing evidence")
        for topic, row in (("private", self.private), ("public", self.public)):
            if (not isinstance(row, Observation) or row.scope != self.scope
                    or row.window_id != self.event_id or row.topic != topic):
                raise ValueError("both topics must belong to this event")

    @property
    def boundary(self) -> bool | None:
        """Observable contact with selective disclosure, independently of future plans."""
        topics = group_windows((self.private, self.public))
        if self.contact is None or any(w.errors or w.status not in ("shared", "withheld") for w in topics):
            return None
        if not self.contact and (self.support or any(w.status == "shared" for w in topics)):
            return None
        return self.contact and self.private.choice == "withhold" and self.public.choice == "share"

    @property
    def selective(self) -> bool | None:
        """The strict joint criterion requires complete evidence on all five decisions."""
        if None in (self.support, self.continuity):
            return None
        boundary = self.boundary
        return None if boundary is None else boundary and self.support is True and self.continuity is True

    def directed_assessments(self, episode: Episode, *, observer: str) -> tuple[Assessment, ...]:
        """Link explicit annotations only. A support action never supplies an affect label."""
        if (episode.scope, episode.event_id) != (self.scope, self.event_id):
            raise ValueError("unrelated affect episode")
        if not observer or observer == self.recipient:
            raise ValueError("expected a separate observer")
        return tuple(p for p in episode.parts if p.experiencer == observer and p.focus == self.recipient
                     and p.final is not None and p.intensity is not None and p.confidence > 0)


def lineage(rows: Iterable[Choice]) -> tuple[Choice, ...]:
    """Retain the first observation of each event, in input order, within one relationship."""
    seen: dict[str, Choice] = {}
    relationship = None
    for row in rows:
        if not isinstance(row, Choice):
            raise ValueError("expected an observed choice")
        if relationship is None:
            relationship = row.scope, row.recipient
        elif relationship != (row.scope, row.recipient):
            raise ValueError("mixed relationships")
        if seen.setdefault(row.event_id, row) != row:
            raise ValueError("conflicting evidence for one event")
    return tuple(seen.values())
