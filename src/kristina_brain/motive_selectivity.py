"""Private test of emotional selectivity on one frozen set of relationship episodes."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from typing import Literal

from .affect_shadow import _key, _utc
from .ambivalence import Report as Feelings
from .cognitive_autonomy import Binding
from .memory_neurons import attend
from .motive_attribution import ExclusiveClaim
from .motive_confidence import Case, Forecast
from .motive_fairness import Standard, _references
from .motive_judgment import Pair, Question, compare
from .motive_reconsideration import _opportunities
from .scene import Row
from .self_inquiry import Tick
from .value_learning import Review as Comparison

VERSION = "motive-selectivity-1"
# Research convention. Both channels may be active or quiet simultaneously.
THRESHOLD = 0.5
Finding = Literal["farther", "closer", "equal_distance", "membership", "unchanged"]
Status = Literal["assessed", "incomplete", "no_basis", "pending", "unknown_trigger", "prompted", "superseded"]


@dataclass(frozen=True, slots=True)
class Impression:
    """A dated observer annotation. Personal tone is separate from emotion and from action value."""

    key: Binding
    feelings: Feelings = field(repr=False)
    basis: str
    known_at: datetime
    tone: Literal[-1, 0, 1] | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", Binding.model_validate(self.key))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        _key(self.basis)
        if type(self.feelings) is not Feelings or self.known_at < self.feelings.episode.at:
            raise ValueError("expected a dated personal annotation")
        if self.tone is not None and (type(self.tone) is not int or self.tone not in (-1, 0, 1)):
            raise ValueError("expected a separate signed appraisal or unknown")


@dataclass(frozen=True, slots=True)
class Sample:
    selected: tuple[Binding, ...]
    distance: Fraction


@dataclass(frozen=True, slots=True)
class Audit:
    prior: Pair = field(repr=False)
    tick: Tick
    state: Feelings = field(repr=False)
    history: tuple[Impression, ...] = field(repr=False)
    control: Sample
    emotional: Sample
    finding: Finding

    @property
    def doubt(self) -> bool:
        """Question the representativeness of this selection only."""
        return self.finding == "farther"

    @property
    def omitted(self) -> tuple[Binding, ...]:
        return tuple(key for key in self.control.selected if key not in self.emotional.selected)


@dataclass(frozen=True, slots=True)
class Result:
    status: Status
    historical: Audit | None = None

    @property
    def current(self) -> Audit | None:
        return self.historical if self.status == "assessed" else None


def _channels(reading: Feelings) -> set[str] | None:
    levels = reading.feelings()
    if levels.first is None or levels.second is None:
        return None
    return {name for name, value in (("warmth", levels.first), ("wariness", levels.second)) if value >= THRESHOLD}


def _history(pair: Pair, impressions: Iterable[Impression], state: Feelings) -> tuple[Impression, ...]:
    qualification = pair.prior.attribution.current
    if qualification is None:
        return ()
    cases = (*qualification.discovery.basis, *qualification.panel.cases)
    events = {r.outcome.enacted.decision.key: r for r in cases}
    if len(events) != len(cases) or len({r.origin for r in cases}) != len(cases):
        return ()  # A continuation cannot be counted as a second independent encounter.
    reserved = _references(qualification)
    if pair.prior.recognition is not None:
        reserved.add(pair.prior.recognition.standard.basis)
    if pair.prior.priorities is not None:
        for comparison in pair.prior.priorities.evidence:
            reserved.update((comparison.basis, comparison.tradeoff.act.event.event_id))
    if state.episode.event_id in reserved:
        raise ValueError("the present reading must be independent of the memory sources")
    reserved.add(state.episode.event_id)
    seen: dict[Binding, Impression] = {}
    for entry in impressions:
        if type(entry) is not Impression:
            raise ValueError("expected typed impressions")
        if entry.known_at >= pair.question.opened_at:
            continue
        if entry.key in seen:
            if seen[entry.key] != entry:
                raise ValueError("conflicting annotations of one episode")
            continue
        case = events.get(entry.key)
        episode = entry.feelings.episode
        if (case is None or entry.feelings.topic != pair.question.topic or episode.event_id != entry.key.event_id
                or episode.at != case.outcome.enacted.decision.fact.source.occurred_at or entry.basis in reserved):
            raise ValueError("unrelated or reused personal evidence")
        seen[entry.key] = entry
        reserved.add(entry.basis)
    if seen.keys() != events.keys() or pair.question.unavailable:
        return ()
    return tuple(sorted(seen.values(), key=lambda r: (r.feelings.episode.at, r.key.source_revision)))


def _distribution(records: tuple[Impression, ...]) -> tuple[Fraction, ...]:
    counts = Counter(r.tone for r in records)
    return tuple(Fraction(counts[tone], len(records)) for tone in (-1, 0, 1))


def _assess(pair: Pair, tick: Tick, state: Feelings, history: tuple[Impression, ...], limit: int) -> Audit | None:
    active = _channels(state)
    if not history or active is None:
        return None
    index: list[Row] = []
    for i, row in enumerate(history):
        channels = _channels(row.feelings)
        if channels is None or row.tone is None:
            return None
        # No appraisal sign, intensity of burden, or goal is visible to the ranker.
        index.append(dict(zone="episode", event_id=row.key.event_id, episode_id=f"episode:{i}",
                          revision=row.key.source_revision, facts=[], cues=["topic", *sorted(channels)], slot=i))

    def select(extra: set[str]) -> tuple[Impression, ...]:
        ranked, _ = attend(index, query={"topic"} | extra, evidence=set(), episode_id=None,
                           verdict=None, limit=limit, now=tick.at, automatic=True, chem=None)
        return tuple(history[r["slot"]] for r in ranked)

    reference = _distribution(history)

    def describe(records: tuple[Impression, ...]) -> Sample:
        distance = sum((abs(a - b) for a, b in zip(_distribution(records), reference, strict=True)), Fraction()) / 2
        return Sample(tuple(r.key for r in records), distance)

    ordinary, influenced = select(set()), select(active)
    control, emotional = describe(ordinary), describe(influenced)
    finding: Finding
    if emotional.distance > control.distance:
        finding = "farther"
    elif emotional.distance < control.distance:
        finding = "closer"
    elif _distribution(ordinary) != _distribution(influenced):
        finding = "equal_distance"
    elif set(control.selected) != set(emotional.selected):
        finding = "membership"
    else:
        finding = "unchanged"
    return Audit(pair, tick, state, history, control, emotional, finding)


def examine(forecast: Forecast, rows: Iterable[Case], *, claim: ExclusiveClaim | None, standard: Standard | None,
            preferences: Iterable[Comparison], ticks: Iterable[Tick], question: Question, at: datetime,
            impressions: Iterable[Impression], state: Feelings, limit: int = 4) -> Result:
    """First separate opportunity after the private judgment. No memory writes or automatic correction."""
    cut = _utc(at)
    if type(limit) is not int or not 1 <= limit <= 128:
        raise ValueError("invalid working memory budget")
    if type(question) is not Question or question.topic != forecast.topic or question.original != claim:
        raise ValueError("unrelated question or interpretation")
    if type(state) is not Feelings or state.topic != forecast.topic:
        raise ValueError("state belongs to another topic or relationship")
    clock = _opportunities(forecast, ticks, cut)
    ledger, prior = tuple(rows), tuple(preferences)

    def snapshot(moment: datetime) -> Pair | None:
        return compare(forecast, ledger, claim=claim, standard=standard, preferences=prior,
                       ticks=clock, question=question, at=moment).current

    opportunities = [t for t in clock if t.at >= question.opened_at]
    if len(opportunities) < 2:
        return Result("pending")
    tick = opportunities[1]
    pair = snapshot(tick.at)
    if pair is None or question.cue is None:
        return Result("no_basis")
    if tick.trigger != "free":
        return Result("unknown_trigger" if tick.trigger is None else "prompted")
    if not pair.tick.at < state.episode.at < tick.at:
        return Result("incomplete")
    history = _history(pair, impressions, state)
    audit = _assess(pair, tick, state, history, limit)
    if audit is None:
        return Result("incomplete")
    if snapshot(cut) is None:
        return Result("superseded", audit)
    return Result("assessed", audit)
