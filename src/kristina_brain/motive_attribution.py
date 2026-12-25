"""Private review of an explicit 'only the repeated request' interpretation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .affect_shadow import _key, _utc
from .cognitive_autonomy import Binding
from .motive_confidence import Case, Forecast, assess
from .motive_discovery import Revision as Discovery
from .motive_discovery import Search, discover
from .motive_reconsideration import _opportunities, _visible
from .self_inquiry import Tick

VERSION = "motive-attribution-1"
Status = Literal["no_claim", "incomplete", "unsupported", "prompted", "qualified", "superseded"]


@dataclass(frozen=True, slots=True)
class ExclusiveClaim:
    """A prior private reading of one burden. Never inferred from the actor's choice."""

    key: Binding
    author: str
    at: datetime
    basis: str
    version: Literal[1] = field(default=1, init=False)
    meaning: Literal["repeated_request_only"] = field(default="repeated_request_only", init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", Binding.model_validate(self.key))
        object.__setattr__(self, "at", _utc(self.at))
        _key(self.basis)
        if self.author != self.key.speaker:
            raise ValueError("only the observer can own the original interpretation")


@dataclass(frozen=True, slots=True)
class Panel:
    # Each tuple is ordered single request, repeated request.
    low: tuple[float, float]
    high: tuple[float, float]
    levels: tuple[int, int]
    cases: tuple[Case, ...] = field(repr=False)

    @property
    def energy_delta(self) -> tuple[float, float]:
        return self.low[0] - self.high[0], self.low[1] - self.high[1]

    @property
    def repeat_delta(self) -> tuple[float, float]:
        return self.low[1] - self.low[0], self.high[1] - self.high[0]


@dataclass(frozen=True, slots=True)
class Qualification:
    parent: ExclusiveClaim
    tick: Tick
    discovery: Discovery = field(repr=False)
    panel: Panel
    version: Literal[2] = field(default=2, init=False)
    meaning: Literal["own_state_also_possible"] = field(default="own_state_also_possible", init=False)


@dataclass(frozen=True, slots=True)
class Review:
    original: ExclusiveClaim | None
    target: Case | None = field(repr=False)
    search: Search = field(repr=False)
    status: Status
    panel: Panel | None = None
    revision: Qualification | None = None

    @property
    def current(self) -> Qualification | None:
        return self.revision if self.status == "qualified" else None


def _target(forecast: Forecast, claim: ExclusiveClaim) -> Case:
    anchors = {(e.action_id, e.version) for g in forecast.grounds for e in g.evidence}
    for row in forecast.snapshot:
        act = row.outcome.enacted
        if (act.decision.key != claim.key
                or (act.action.event.event_id, row.outcome.assessment.version) not in anchors):
            continue
        view = act.decision.experience.view
        if (row.encounter is None or row.encounter.repeated is not True
                or view.burden is None or not 0 < view.burden <= 10
                or not view.at < claim.at < forecast.at):
            raise ValueError("need a prior personal reading of a rated repeated request")
        return row
    raise ValueError("claim does not concern this forecast's original decision")


def _panel(ledger: tuple[Case, ...], support: Discovery, target: Case, at: datetime) -> Panel | None:
    """Fixed four-episode design. No choosing a convenient subset or averaging continuations."""
    forecast = support.audit.forecast
    rule = support.selected
    if rule is None or rule.name != "energy":
        return None
    labels = _visible(ledger, at)
    used = {r.origin for r in labels.values()
            if r.outcome.enacted.trace.decision.fact.source.occurred_at <= support.tick.at}
    cells: dict[tuple[bool, bool], float] = {}
    levels: dict[bool, int] = {}
    cases = []
    for group in assess(forecast, ledger, at=at).checks:
        if group.origin in used:
            continue
        if len(group.evidence) != 1:
            return None
        row = labels[group.evidence[0].action_id]
        encounter = row.encounter
        burden = row.outcome.enacted.decision.experience.view.burden
        if encounter is None or encounter.repeated is None or burden is None or not 0 <= burden <= 10:
            return None
        energy = dict(row.measurements)["energy"]
        high = 2 * energy >= rule.twice_cut
        key = high, encounter.repeated
        if levels.setdefault(high, energy) != energy or key in cells:
            return None
        cells[key] = burden
        cases.append(row)
    if len(cells) != 4 or levels[False] != dict(target.measurements)["energy"]:
        return None
    return Panel((cells[False, False], cells[False, True]), (cells[True, False], cells[True, True]),
                 (levels[False], levels[True]), tuple(cases))


def review(forecast: Forecast, rows: Iterable[Case], *, claim: ExclusiveClaim | None,
           ticks: Iterable[Tick], at: datetime) -> Review:
    """Replay the first opportunity after a complete, independent burden comparison."""
    cut = _utc(at)
    ledger = tuple(rows)
    clock = _opportunities(forecast, ticks, cut)
    search = discover(forecast, ledger, ticks=clock, at=cut)
    if claim is None:
        return Review(None, None, search, "no_claim")
    if type(claim) is not ExclusiveClaim:
        raise ValueError("expected a typed earlier interpretation")
    target = _target(forecast, claim)
    support = next((r for r in search.revisions if r.phase == "supported"), None)
    if (support is None or support.selected is None or support.selected.name != "energy"
            or any(r.encounter is None for r in support.basis)):
        return Review(claim, target, search, "superseded" if search.superseded else "incomplete")

    status: Status = "incomplete"
    panel = None
    revision = None
    for tick in clock:
        if tick.at <= support.tick.at:
            continue
        panel = _panel(ledger, support, target, tick.at)
        if panel is None:
            continue
        # A contradiction or withdrawal already visible at this tick blocks a new reading.
        then = discover(forecast, ledger, ticks=clock, at=tick.at)
        if then.current is None or then.current.phase != "supported":
            status = "unsupported"
        elif tick.trigger != "free":
            status = "prompted"
        elif min(panel.energy_delta) <= 0:
            status = "unsupported"
        else:
            revision = Qualification(claim, tick, support, panel)
            status = "qualified"
        break
    if (search.superseded or search.current is None or search.current.phase != "supported"
            or (panel is not None and panel != _panel(ledger, support, target, cut))):
        status = "superseded"
    return Review(claim, target, search, status, panel, revision)
