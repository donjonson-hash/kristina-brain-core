"""Offline formation of a private wish and a distinct public decision for one farewell."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, get_args

from .affect_contour import Frame
from .affect_shadow import Episode, _key, _unit, _utc
from .cognitive_autonomy import Decision, Feeling, Intent, Meaning
from .cognitive_input import Fact
from .recovery import Recovery

Aim = Literal["farewell", "plan_route", "write_first", "pause"]
Reason = Literal["weak", "ambiguous", "unrated", "risk", "chosen"]
# Research assumptions, not calibrated thresholds.
MIN_STRENGTH = 0.5
MIN_LEAD = 0.05


@dataclass(frozen=True, slots=True)
class Experience:
    """A prior personal appraisal and/or verified outcome, never a generated suggestion."""

    event: Episode
    observer: str
    recipient: str
    synthetic: bool
    known_at: datetime
    aim: Aim
    would_repeat: bool | None
    kept_promise: bool | None = None

    def __post_init__(self) -> None:
        _key(self.observer)
        _key(self.recipient)
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if self.observer == self.recipient or type(self.synthetic) is not bool or self.known_at < self.event.at:
            raise ValueError("invalid source of experience")
        if self.aim not in get_args(Aim) or any(
            x is not None and type(x) is not bool for x in (self.would_repeat, self.kept_promise)
        ):
            raise ValueError("need a known aim and explicit answers")
        if self.kept_promise is not None and self.aim not in ("plan_route", "write_first"):
            raise ValueError("no promise to evaluate")
        if self.would_repeat is None and self.kept_promise is None:
            raise ValueError("no observation")


@dataclass(frozen=True, slots=True)
class Score:
    aim: Aim
    impulse: float
    repeat_count: int
    preference: float
    outcome_count: int
    forecast: float | None

    @property
    def strength(self) -> float:
        return (self.impulse + self.preference) / 2


@dataclass(frozen=True, slots=True)
class Formation:
    """Private result. Only decision.public may be given to the renderer."""

    decision: Decision
    scores: tuple[Score, ...]
    evidence_ids: tuple[str, ...]
    wish: Aim | None
    promise_value: float | None
    reason: Reason


def _score(aim: Aim, impulse: float, rows: Iterable[Experience]) -> Score:
    own = [r for r in rows if r.aim == aim]
    repeats = [r.would_repeat for r in own if r.would_repeat is not None]
    outcomes = [r.kept_promise for r in own if r.kept_promise is not None]
    preference = (1 + sum(repeats)) / (2 + len(repeats))
    forecast = (1 + sum(outcomes)) / (2 + len(outcomes)) if outcomes else None
    return Score(aim, impulse, len(repeats), preference, len(outcomes), forecast)


def form(fact: Fact, experience: Recovery, frame: Frame, *, version: int,
         history: Iterable[Experience], feelings: frozenset[Feeling]) -> Formation:
    """Evaluate a fixed menu before rendering. No model, transport or disclosure inputs."""
    source = fact.source
    event, binding = frame.step.episode, frame.binding
    relation = (fact.scope, source.observer_id, source.author_id)
    if (binding is None or (event.scope, binding.observer, binding.recipient) != relation
            or event.event_id != source.event_id or event.at != source.occurred_at
            or event.at >= experience.view.at):
        raise ValueError("need an affect frame for this exact observation before decision time")

    seen: dict[str, Experience] = {}
    for row in history:
        if row.known_at >= experience.view.at:
            continue
        if ((row.event.scope, row.observer, row.recipient) != relation
                or row.synthetic != (source.kind == "synthetic")
                or row.event.at >= event.at or row.event.event_id == event.event_id):
            raise ValueError("expected a distinct prior episode in this relationship")
        if seen.setdefault(row.event.event_id, row) != row:
            raise ValueError("conflicting appraisals of one episode")

    drives = frame.with_stimulus.desires
    for name in ("talk", "ask", "share", "be_alone"):
        _unit(drives[name])
    scores = (
        _score("farewell", drives["talk"], seen.values()),
        _score("plan_route", (drives["ask"] + drives["share"]) / 2, seen.values()),
        _score("write_first", drives["talk"], seen.values()),
        _score("pause", drives["be_alone"], seen.values()),
    )
    return _choose(fact, experience, version, feelings, scores, tuple(sorted(seen)))


def _choose(fact: Fact, experience: Recovery, version: int, feelings: frozenset[Feeling],
            scores: tuple[Score, ...], evidence_ids: tuple[str, ...]) -> Formation:
    """Shared thresholds, promise checks and private/public boundary for offline contrasts."""
    top, runner_up = sorted(scores, key=lambda item: item.strength, reverse=True)[:2]

    def result(reason: Reason, wish: Aim | None = None, value: float | None = None) -> Formation:
        choice: Literal["speak", "pause"] | None = None
        selected = None
        if reason == "chosen" and wish is not None:
            if wish == "pause":
                choice = "pause"
            else:
                choice = "speak"
                selected = Meaning(content=frozenset({"farewell"}), disclosed=frozenset(),
                                   commitments=frozenset() if wish == "farewell" else frozenset({wish}))
        intent = Intent(feelings=feelings, allowed=frozenset(), choice=choice, selected=selected)
        return Formation(Decision(fact, experience, version, intent), scores, evidence_ids, wish, value, reason)

    if top.strength <= MIN_STRENGTH:
        return result("weak")
    if top.strength - runner_up.strength <= MIN_LEAD + 1e-12:
        return result("ambiguous")
    if top.aim in ("farewell", "pause"):
        return result("chosen", top.aim)

    # Wanting an activity gives no automatic authority to promise it.
    q, burden = top.forecast, experience.view.burden
    if q is None or burden is None:
        return result("unrated", top.aim)
    _unit(burden / 10)
    value = q - (1 - q) * (1 + burden / 10)
    if value <= 1e-12:
        return result("risk", top.aim, value)
    return result("chosen", top.aim, value)
