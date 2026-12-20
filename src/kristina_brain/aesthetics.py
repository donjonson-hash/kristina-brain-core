"""Balanced private comparisons across subjects. No extraction of features from text."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import product

Bits = tuple[int, int, int]
_CUBE: tuple[Bits, ...] = tuple((a, b, c) for a, b, c in product((0, 1), repeat=3))


@dataclass(frozen=True, slots=True)
class Rating:
    subject: str
    bits: Bits
    version: int
    score: int

    def __post_init__(self) -> None:
        if (not isinstance(self.subject, str) or not self.subject.strip() or self.subject.strip() != self.subject
                or type(self.bits) is not tuple or len(self.bits) != 3
                or any(type(x) is not int or x not in (0, 1) for x in self.bits)
                or type(self.version) is not int or self.version not in (0, 1)
                or type(self.score) is not int or self.score not in range(5)):
            raise ValueError("invalid visual rating")


@dataclass(frozen=True, slots=True)
class Direction:
    axis: int
    value: int
    # For each version, one (wins, ties, losses) triple per subject.
    pairs: tuple[tuple[tuple[int, int, int], ...], ...]

    @property
    def support(self) -> tuple[int, ...]:
        return tuple(sum(w > loss for w, _, loss in rows) for rows in self.pairs)

    @property
    def rank(self) -> tuple[int, int]:
        return min(self.support), min(sum(w-loss for w, _, loss in rows) for rows in self.pairs)


@dataclass(frozen=True, slots=True)
class Pattern:
    subjects: tuple[str, ...] = field(repr=False)
    directions: tuple[Direction, ...] = field(repr=False)
    selected: Direction | None


def _compare(ratings: Iterable[Rating]) -> tuple[tuple[str, ...], tuple[Direction, ...]]:
    scores: dict[tuple[str, int, Bits], int] = {}
    for rating in ratings:
        key = rating.subject, rating.version, rating.bits
        if key in scores:
            raise ValueError("duplicate visual rating")
        scores[key] = rating.score
    subjects = tuple(sorted({subject for subject, _, _ in scores}))
    if not subjects or len(scores) != len(subjects)*16:
        raise ValueError("expected two complete versions of each subject")

    def contrast(subject: str, version: int, axis: int, value: int) -> tuple[int, int, int]:
        wins = losses = 0
        for bits in _CUBE:
            if bits[axis] != value:
                continue
            other = list(bits)
            other[axis] = 1 - value
            opposite = other[0], other[1], other[2]
            difference = scores[subject, version, bits] - scores[subject, version, opposite]
            wins += difference > 0
            losses += difference < 0
        return wins, 4-wins-losses, losses

    return subjects, tuple(
        Direction(axis, value, tuple(tuple(contrast(s, v, axis, value) for s in subjects) for v in (0, 1)))
        for axis, value in product(range(3), (0, 1))
    )


def infer(ratings: Iterable[Rating]) -> Pattern:
    """Require a strict majority in each wording and a unique best direction."""
    subjects, directions = _compare(ratings)
    if len(subjects) < 6:
        raise ValueError("expected at least six training subjects")
    eligible = [d for d in directions if 2 * min(d.support) > len(subjects)]
    best = max((d.rank for d in eligible), default=None)
    winners = [d for d in eligible if d.rank == best]
    return Pattern(subjects, directions, winners[0] if len(winners) == 1 else None)


def validate(pattern: Pattern, ratings: Iterable[Rating]) -> Direction | None:
    """Score only the frozen training direction, never optimise on the new subjects."""
    subjects, directions = _compare(ratings)
    if len(subjects) < 4 or set(subjects).intersection(pattern.subjects):
        raise ValueError("expected four or more unseen subjects")
    selected = pattern.selected
    if selected is None:
        return None
    return next(d for d in directions if (d.axis, d.value) == (selected.axis, selected.value))
