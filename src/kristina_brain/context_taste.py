"""Learn a repeatable reversal across two states, with a separate confirmation panel."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product

Vote = int | None
Switch = tuple[int, int]  # feature axis, value preferred at high energy


@dataclass(frozen=True, slots=True)
class Comparison:
    """Canonical feature values, never left/right positions. None denotes a tie."""

    subject: str
    axis: int
    fixed: int
    votes: tuple[Vote, Vote, Vote, Vote]  # low twice, then high twice

    def __post_init__(self) -> None:
        if (not isinstance(self.subject, str) or not self.subject or self.subject.strip() != self.subject
                or type(self.axis) is not int or self.axis not in range(3)
                or type(self.fixed) is not int or self.fixed not in range(4)
                or type(self.votes) is not tuple or len(self.votes) != 4
                or any(v is not None and (type(v) is not int or v not in (0, 1)) for v in self.votes)):
            raise ValueError("invalid paired comparison")

    @property
    def outcome(self) -> str:
        low, again, high, repeat = self.votes
        if low != again or high != repeat:
            return "unstable"
        if low == high:
            return "both_tied" if low is None else "same"
        return "one_tied" if low is None or high is None else "reversed"


@dataclass(frozen=True, slots=True)
class Panel:
    subjects: tuple[str, ...]
    # Rows are indexed by feature, then preferred value at high energy.
    support: tuple[tuple[int, int], ...]
    # Within each subject, number of strict reversals towards 0 and 1 for each feature.
    counts: tuple[tuple[tuple[int, int], ...], ...]


def summarize(rows: Iterable[Comparison]) -> Panel:
    indexed = {}
    for row in rows:
        slot = row.subject, row.axis, row.fixed
        if slot in indexed:
            raise ValueError("duplicate comparison")
        indexed[slot] = row
    subjects = tuple(sorted({subject for subject, _, _ in indexed}))
    if len(subjects) != 6 or len(indexed) != 72:
        raise ValueError("expected six complete subjects")

    def counts(subject: str, axis: int) -> tuple[int, int]:
        pairs = (indexed[subject, axis, fixed] for fixed in range(4))
        switches = [r.votes[2] for r in pairs if r.outcome == "reversed"]
        return switches.count(0), switches.count(1)

    totals = tuple(tuple(counts(s, axis) for axis in range(3)) for s in subjects)
    support = tuple((sum(group[a][0] >= 2 and group[a][1] == 0 for group in totals),
                     sum(group[a][1] >= 2 and group[a][0] == 0 for group in totals)) for a in range(3))
    return Panel(subjects, support, totals)


def nominate(panel: Panel) -> Switch | None:
    """Use only the first panel. Ties and support below four leave the choice open."""
    best = max(max(pair) for pair in panel.support)
    winners = [(a, value) for a, value in product(range(3), (0, 1)) if panel.support[a][value] == best]
    return winners[0] if best >= 4 and len(winners) == 1 else None


def confirm(training: Panel, test: Panel) -> Switch | None:
    if set(training.subjects).intersection(test.subjects):
        raise ValueError("reused subject")
    rule = nominate(training)
    return rule if rule is not None and test.support[rule[0]][rule[1]] >= 4 else None
