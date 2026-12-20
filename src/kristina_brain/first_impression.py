"""Freeze the current choice before disclosing one earlier sandbox observation."""
from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from datetime import datetime
from typing import Literal

from .context_taste import Vote
from .taste_memory import TasteMemory, _identifier, _utc

Source = Literal["hidden", "mark", "self"]


def _check_vote(value: Vote) -> None:
    if value is not None and (type(value) is not int or value not in (0, 1)):
        raise ValueError("expected a canonical feature value or a tie")


@dataclass(frozen=True, slots=True)
class FirstImpression:
    """The common starting point for every continuation, with no history attached."""

    observer: str
    at: datetime
    subject: str
    axis: int
    fixed: int
    first: Vote

    def __post_init__(self) -> None:
        if (not _identifier(self.observer) or not _identifier(self.subject)
                or type(self.axis) is not int or self.axis not in range(3)
                or type(self.fixed) is not int or self.fixed not in range(4)):
            raise ValueError("invalid observer or scene key")
        _check_vote(self.first)
        object.__setattr__(self, "at", _utc(self.at))

    def branch(self, source: Source, *, memory: TasteMemory | None = None, level: int | None = None) -> Review:
        """Level selects the historical energy snapshot, independent of today's state."""
        return Review(self, source, memory, level)


@dataclass(frozen=True, slots=True)
class Review:
    """Store only the disclosed cue. The hidden control never reads a snapshot."""

    impression: FirstImpression
    source: Source
    memory: InitVar[TasteMemory | None]
    level: InitVar[int | None]
    cue: Vote = field(init=False)

    def __post_init__(self, memory: TasteMemory | None, level: int | None) -> None:
        item = self.impression
        if type(item) is not FirstImpression or type(self.source) is not str or self.source not in ("hidden", "mark", "self"):
            raise ValueError("invalid review")
        if self.source == "hidden":
            if memory is not None or level is not None:
                raise ValueError("hidden review cannot receive history")
            cue = None
        else:
            if type(memory) is not TasteMemory or type(level) is not int or memory.at >= item.at:
                raise ValueError("expected an earlier snapshot and an explicit historical level")
            cue = memory.recall(observer=item.observer, at=item.at, level=level, subject=item.subject,
                                axis=item.axis, fixed=item.fixed)
            if cue is None:
                raise ValueError("no matching historical choice")
        object.__setattr__(self, "cue", cue)

    def finish(self, final: Vote) -> Decision:
        return Decision(self, final)


@dataclass(frozen=True, slots=True)
class Decision:
    review: Review
    final: Vote

    def __post_init__(self) -> None:
        if type(self.review) is not Review:
            raise ValueError("expected a review")
        _check_vote(self.final)
