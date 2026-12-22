"""Private, contextual grounds for self-respect, self-acceptance and trust in later choices."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from .affect_shadow import _key, _utc
from .direction_gap import Finding
from .self_inquiry import Tick
from .self_standards import Forecast, Position, Report, Source, replay
from .value_discovery import Comparison

if TYPE_CHECKING:
    from .engine import BrainEngine


@dataclass(frozen=True, slots=True)
class Record:
    closer: tuple[str, ...]
    farther: tuple[str, ...]

    @property
    def estimate(self) -> float | None:
        """Smoothed conditional rate, withheld in the absence of any trials."""
        count = len(self.closer) + len(self.farther)
        return (len(self.closer) + 1) / (count + 2) if count else None


@dataclass(frozen=True, slots=True)
class Prediction:
    event: str
    at: datetime
    prior: Record


@dataclass(frozen=True, slots=True)
class Reading:
    comparison: Comparison
    tick: Tick


@dataclass(frozen=True, slots=True)
class Regard:
    readings: tuple[Reading, ...]
    endorsed: tuple[str, ...]
    reconsidered: tuple[str, ...]
    acceptance: bool | None
    trust: float | None

    @property
    def respect(self) -> float | None:
        """Signed evidence from specific choices, never a rating of the whole person."""
        yes, no = len(self.endorsed), len(self.reconsidered)
        return (yes - no) / (yes + no + 2) if yes + no else None


def _record(choices: tuple[Finding, ...], cut: datetime) -> Record:
    # A notice and a retrospective preference are both irrelevant to this denominator.
    closer, farther = [], []
    for item in choices:
        if item.fact is None or item.fact.known_at >= cut:
            continue
        key = item.prospect.scene.event
        if item.result == "closer":
            closer.append(key)
        elif item.result == "farther":
            farther.append(key)
    return Record(tuple(closer), tuple(farther))


@dataclass(frozen=True, slots=True)
class Snapshot:
    """A single replay cut. Counterfactual private reviews can share immutable behavioral facts."""
    at: datetime
    context: str
    standards: Report
    clock: tuple[Tick, ...]
    reserved: frozenset[str]
    choices: tuple[Finding, ...]

    @property
    def record(self) -> Record:
        return _record(self.choices, self.at)

    @property
    def predictions(self) -> tuple[Prediction, ...]:
        """Reconstruct the evidence available strictly before each opportunity."""
        return tuple(Prediction(f.prospect.scene.event, f.prospect.scene.at,
                                _record(self.choices, f.prospect.scene.at)) for f in self.choices)

    def evaluate(self, comparisons: Iterable[Comparison] = ()) -> Regard:
        acts = {f.prospect.scene.event: f for f in self.choices}
        versions: dict[str, dict[int, Comparison]] = {}
        for row in comparisons:
            if not isinstance(row, Comparison):
                raise ValueError("only the actor's private comparisons are admissible")
            if row.known_at >= self.at:
                continue
            item = acts.get(row.key)
            if (item is None or item.fact is None or item.fact.case != row.case
                    or row.author != item.fact.case.act.observer or row.at <= item.fact.known_at):
                raise ValueError("need the exact confirmed choice before the owner's review")
            book = versions.setdefault(row.key, {})
            if book.setdefault(row.version, row) != row:
                raise ValueError("conflicting private comparison")

        used = set(self.reserved)
        readings: list[Reading] = []
        endorsed: list[str] = []
        reconsidered: list[str] = []
        for key, book in sorted(versions.items()):
            previous = None
            for index in range(1, len(book) + 1):
                item_version = book.get(index)
                if (item_version is None or item_version.basis in used
                        or (previous and previous.known_at >= item_version.at)):
                    raise ValueError("need consecutive comparisons with independent grounds")
                used.add(item_version.basis)
                previous = item_version
                tick = next((t for t in self.clock if t.at > item_version.known_at), None)
                newer = book.get(index + 1)
                if not tick or tick.trigger != "free" or (newer and newer.known_at < tick.at):
                    continue
                if acts[key].result not in ("closer", "farther", "tie"):
                    continue
                readings.append(Reading(item_version, tick))
                # A pending, prompted or undecided revision cannot revive an old vote.
                if newer is None and item_version.vote:
                    (endorsed if item_version.vote > 0 else reconsidered).append(key)

        readings.sort(key=lambda r: (r.tick.at, r.comparison.key))
        current = self.standards.current
        related = current is not None and any(
            f.prospect.scene.context == self.context for f in current.question.evidence)
        acceptance = self.standards.stance("self_acceptance") if related else None
        withdrawn = related and self.standards.stance("pursuit") is False
        trust = self.record.estimate if self.standards.active_intention and not withdrawn else None
        return Regard(tuple(readings), tuple(endorsed), tuple(reconsidered), acceptance, trust)


async def capture(engine: BrainEngine, source: Source, *, outlook_basis: str, context: str, at: datetime,
                  forecasts: Iterable[Forecast] = (), positions: Iterable[Position] = ()) -> Snapshot:
    """Use the complete stage 16 record and a separately bound stage 17 stance."""
    cut = _utc(at)
    _key(context)
    _key(outlook_basis)
    estimates = tuple(f for f in forecasts if f.known_at < cut)
    report = await replay(engine, source, outlook_basis=outlook_basis, at=cut, forecasts=estimates, positions=positions)
    reserved = source.reserved(cut)
    reserved.update(f.basis for f in estimates)
    reserved.update(p.basis for p in report.positions)
    clock = tuple(sorted({t for t in source.ticks if t.at < cut}, key=lambda t: t.at))
    choices = tuple(f for f in report.findings if f.prospect.scene.context == context)
    return Snapshot(cut, context, report, clock, frozenset(reserved), choices)
