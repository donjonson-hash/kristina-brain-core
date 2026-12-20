"""A read-only snapshot of one observer's repeatable choices in an offline panel."""
from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from .context_taste import Comparison, Vote, summarize


def _identifier(value: str) -> bool:
    return type(value) is str and 0 < len(value) <= 128 and value.isprintable() and not any(c.isspace() for c in value)


def _utc(at: datetime) -> datetime:
    if not isinstance(at, datetime) or at.utcoffset() is None:
        raise ValueError("expected a timezone-aware time")
    return at.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class Revisit:
    """A separate record. Neither a present choice nor an old one overrides the other."""

    previous: Vote
    current: tuple[Vote, Vote]

    def __post_init__(self) -> None:
        if (type(self.current) is not tuple or len(self.current) != 2
                or any(v is not None and (type(v) is not int or v not in (0, 1))
                       for v in (self.previous, *self.current))):
            raise ValueError("expected two canonical choices or ties")

    @property
    def outcome(self) -> Literal["unstable", "tie", "decisive", "same", "opposite"]:
        first, second = self.current
        if first != second:
            return "unstable"
        if first is None:
            return "tie"
        if self.previous is None:
            return "decisive"
        return "same" if first == self.previous else "opposite"


@dataclass(frozen=True, slots=True, repr=False)
class TasteMemory:
    """Each of six subjects has 12 slots, ordered by axis then fixed features."""

    observer: str
    at: datetime
    level: int
    _subjects: tuple[str, ...]
    _choices: str

    def __post_init__(self) -> None:
        if (not _identifier(self.observer) or type(self.level) is not int or self.level not in (0, 1)
                or type(self._subjects) is not tuple or len(self._subjects) != 6
                or not all(_identifier(s) for s in self._subjects)
                or self._subjects != tuple(sorted(set(self._subjects)))
                or type(self._choices) is not str or len(self._choices) != 72 or set(self._choices) - set("01.")):
            raise ValueError("invalid taste memory")
        object.__setattr__(self, "at", _utc(self.at))

    @classmethod
    def capture(cls, rows: Iterable[Comparison], *, observer: str, at: datetime, level: int) -> TasteMemory:
        if type(level) is not int or level not in (0, 1):
            raise ValueError("expected an energy level index")
        panel = tuple(rows)
        subjects = summarize(panel).subjects
        choices = []
        for row in sorted(panel, key=lambda r: (r.subject, r.axis, r.fixed)):
            a, b = row.votes[2 * level:2 * level + 2]
            choices.append(str(a) if a is not None and a == b else ".")
        return cls(observer, at, level, subjects, "".join(choices))

    def recall(self, *, observer: str, at: datetime, level: int, subject: str, axis: int, fixed: int) -> int | None:
        if (observer != self.observer or type(level) is not int or level != self.level
                or subject not in self._subjects or type(axis) is not int or axis not in range(3)
                or type(fixed) is not int or fixed not in range(4) or _utc(at) < self.at):
            return None
        marker = self._choices[self._subjects.index(subject) * 12 + axis * 4 + fixed]
        return None if marker == "." else int(marker)

    def compare(self, current: tuple[Vote, Vote], *, observer: str, at: datetime, level: int,
                subject: str, axis: int, fixed: int) -> Revisit:
        """Look up the past only after accepting a completed pair of new ratings."""
        old = self.recall(observer=observer, at=at, level=level, subject=subject, axis=axis, fixed=fixed)
        return Revisit(old, current)

    def checkpoint(self) -> str:
        return json.dumps(["taste.v1", self.observer, self.at.isoformat(), self.level, self._subjects, self._choices],
                          separators=(",", ":"))

    @classmethod
    def restore(cls, data: str) -> TasteMemory:
        """Decode a trusted host's snapshot. The array layout admits no duplicate keys."""
        if type(data) is not str or len(data) > 16384:
            raise ValueError("invalid taste checkpoint")
        try:
            raw = json.loads(data)
        except RecursionError as exc:
            raise ValueError("invalid taste checkpoint") from exc
        if (not isinstance(raw, list) or len(raw) != 6 or raw[0] != "taste.v1"
                or not isinstance(raw[2], str) or not isinstance(raw[4], list)):
            raise ValueError("invalid taste checkpoint")
        return cls(raw[1], datetime.fromisoformat(raw[2]), raw[3], tuple(raw[4]), raw[5])
