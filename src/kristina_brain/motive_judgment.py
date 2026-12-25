"""Private prospective comparison from retrieved episodes, without a new social event."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .affect_shadow import _utc
from .ambivalence import Topic
from .cognitive_autonomy import Binding
from .memory_neurons import attend
from .motive_attribution import ExclusiveClaim
from .motive_confidence import Case, Forecast
from .motive_fairness import Result, Standard, replay
from .motive_reconsideration import _opportunities
from .scene import Row
from .self_inquiry import Tick
from .value_learning import Review as Comparison

VERSION = "motive-judgment-1"
Status = Literal["pending", "outside_protocol", "prompted", "unknown_trigger", "no_basis", "superseded", "compared"]


@dataclass(frozen=True, slots=True)
class Question:
    """Host-attested conditions for a single later private thought, not a new message."""

    topic: Topic
    original: ExclusiveClaim
    opened_at: datetime
    energy: int
    cue: Literal["episode", "context"] | None
    alone: bool | None
    new_contact: bool | None
    reward_expected: bool | None
    limit: int = 5
    unavailable: tuple[Binding, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "opened_at", _utc(self.opened_at))
        if type(self.topic) is not Topic or type(self.original) is not ExclusiveClaim:
            raise ValueError("need the original dated interpretation and topic")
        if type(self.energy) is not int or not 0 <= self.energy <= 100 or self.cue not in ("episode", "context", None):
            raise ValueError("invalid hypothetical condition or cue")
        if any(x is not None and type(x) is not bool for x in (self.alone, self.new_contact, self.reward_expected)):
            raise ValueError("unknown circumstances must remain unknown")
        if type(self.limit) is not int or not 1 <= self.limit <= 5 or type(self.unavailable) is not tuple:
            raise ValueError("invalid memory budget or unavailable sources")
        object.__setattr__(self, "unavailable", tuple(Binding.model_validate(k) for k in self.unavailable))


@dataclass(frozen=True, slots=True)
class Recall:
    key: Binding
    energy: int
    repeated: bool
    burden: float
    route: str
    activation: float


@dataclass(frozen=True, slots=True)
class Judgment:
    """Conditional analogy in burden points. None is not a forecast of zero."""

    energy: int
    once: float
    repeated: float

    @property
    def delta(self) -> float:
        return self.repeated - self.once


@dataclass(frozen=True, slots=True)
class Branch:
    recalled: tuple[Recall, ...]
    missing: tuple[Binding, ...]
    judgment: Judgment | None


@dataclass(frozen=True, slots=True)
class Pair:
    question: Question
    tick: Tick
    prior: Result = field(repr=False)
    control: Branch
    informed: Branch

    @property
    def changed(self) -> bool:
        return self.control.judgment != self.informed.judgment


@dataclass(frozen=True, slots=True)
class Report:
    status: Status
    historical: Pair | None = None

    @property
    def current(self) -> Pair | None:
        return self.historical if self.status == "compared" else None


def _judge(question: Question, recalled: tuple[Recall, ...]) -> Judgment | None:
    # Neither the wish nor the stored aggregate contrasts are inputs to the judgment.
    anchor = question.original.key
    if not any(r.key == anchor for r in recalled):
        return None
    cells = {(r.energy, r.repeated): r.burden for r in recalled if r.key != anchor}
    levels = {energy for energy, _ in cells}
    if len(cells) != 4 or len(levels) != 2 or question.energy not in levels:
        return None
    return Judgment(question.energy, cells[question.energy, False], cells[question.energy, True])


def _recall(question: Question, sources: tuple[Case, ...], tick: Tick, *, expand: bool) -> Branch:
    if question.cue is None:
        return Branch((), (), None)
    index: list[Row] = []
    by_id: dict[str, Case] = {}
    anchor = question.original.key
    for row in sources:
        key = row.outcome.enacted.decision.key
        if row.encounter is None or row.encounter.repeated is None or key.source_id in by_id:
            raise ValueError("expected distinct, annotated episodes")
        by_id[key.source_id] = row
        # The original episode can activate repetitions by association. Only
        # the four independent comparisons carry the common contrast cue.
        cues = ["repeated" if row.encounter.repeated else "once"]
        if key != anchor:
            cues.append("compare-requests")
        index.append(dict(zone="episode", episode_id=key.source_id, event_id=key.event_id,
                          revision=key.source_revision, facts=[], cues=cues))
    for unavailable in question.unavailable:
        item = by_id.get(unavailable.source_id)
        if item is None or item.outcome.enacted.decision.key != unavailable:
            raise ValueError("unavailable reference belongs to another episode or version")

    query = {"compare-requests"} if expand or question.cue == "context" else set()
    hits, _ = attend(index, query=query, evidence={anchor.event_id}, episode_id=anchor.source_id,
                     verdict=None, limit=question.limit, now=tick.at, automatic=True, chem=None)
    recalled = []
    missing = []
    for hit in hits:
        row = by_id[hit["episode_id"]]
        decision = row.outcome.enacted.decision
        if decision.key in question.unavailable:
            missing.append(decision.key)
            continue
        encounter = row.encounter
        burden = decision.experience.view.burden
        if encounter is None or encounter.repeated is None or burden is None:
            raise ValueError("missing personal observation")
        recalled.append(Recall(decision.key, dict(row.measurements)["energy"], encounter.repeated,
                               burden, hit["reason"], hit["activation"]))
    records = tuple(recalled)
    return Branch(records, tuple(missing), _judge(question, records))


def compare(forecast: Forecast, rows: Iterable[Case], *, claim: ExclusiveClaim | None, standard: Standard | None,
            preferences: Iterable[Comparison], ticks: Iterable[Tick], question: Question, at: datetime) -> Report:
    """Ablate only the attention route. Preserve a historical result if its basis is later withdrawn."""
    cut = _utc(at)
    if type(question) is not Question or question.topic != forecast.topic or question.original != claim:
        raise ValueError("unrelated question or interpretation")
    clock = _opportunities(forecast, ticks, cut)
    tick = next((t for t in clock if question.opened_at <= t.at), None)
    if tick is None:
        return Report("pending")
    if question.alone is not True or question.new_contact is not False or question.reward_expected is not False:
        return Report("outside_protocol")
    if tick.trigger != "free":
        return Report("unknown_trigger" if tick.trigger is None else "prompted")
    if tick.at == question.opened_at:
        return Report("unknown_trigger")  # No ordering between cue and opportunity.
    ledger, history = tuple(rows), tuple(preferences)

    def snapshot(moment: datetime) -> Result:
        return replay(forecast, ledger, claim=claim, standard=standard, preferences=history, ticks=clock, at=moment)

    prior = snapshot(tick.at)
    if prior.attribution.status == "superseded":
        return Report("superseded")
    target, qualification = prior.attribution.target, prior.attribution.current
    if (target is None or qualification is None or prior.comparison_tick is None
            or prior.comparison_tick.at >= question.opened_at):
        return Report("no_basis")

    sources = (target, *qualification.panel.cases)
    control = _recall(question, sources, tick, expand=False)
    informed = _recall(question, sources, tick, expand=prior.current is not None)
    pair = Pair(question, tick, prior, control, informed)
    if snapshot(cut).attribution.current != qualification:
        return Report("superseded", pair)
    return Report("compared", pair)
