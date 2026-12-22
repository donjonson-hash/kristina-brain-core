"""One prospective, private promise. No transport, public commitment or execution."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .affect_shadow import _key, _unit, _utc
from .direction_gap import Prospect, projected_losses
from .self_direction import EPS, Formation
from .self_inquiry import Tick
from .self_regard import Record, Snapshot, capture
from .self_review import _check
from .self_standards import Assessment, Forecast, Position, Source

if TYPE_CHECKING:
    from .engine import BrainEngine

Readiness = Literal["favorable", "unfavorable", "tie", "unknown", "unavailable", "unaligned", "inactive"]
Status = Literal["pending", "expired", "not_free", "considered", "stale", "not_ready", "declined", "promised"]


@dataclass(frozen=True, slots=True)
class Wish:
    """The owner's wish for a specific alternative, independent of any intention."""
    prospect: Prospect
    author: str
    aim: str
    basis: str
    at: datetime
    known_at: datetime

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        scene = self.prospect.scene
        if (self.author != scene.study.observer or self.aim not in (scene.first.aim, scene.second.aim)
                or not self.prospect.known_at < self.at <= self.known_at):
            raise ValueError("need a later personal wish for an available option")


@dataclass(frozen=True, slots=True)
class Terms:
    """Incremental value and burden of committing, relative to just keeping the intention."""
    wish: Wish
    author: str
    basis: str
    at: datetime
    known_at: datetime
    close: datetime
    benefit: float | None
    burden: float | None
    cost: float | None

    def __post_init__(self) -> None:
        _key(self.basis)
        for name in ("at", "known_at", "close"):
            object.__setattr__(self, name, _utc(getattr(self, name)))
        if self.author != self.wish.author or not self.wish.known_at < self.at <= self.known_at < self.close:
            raise ValueError("need the owner's separate proposal before the decision window closes")
        for x in (self.benefit, self.burden, self.cost):
            if x is not None:
                _unit(x)


@dataclass(frozen=True, slots=True)
class Review:
    terms: Terms
    tick: Tick
    formation: Formation
    standard: Assessment | None
    record: Record
    trust: float | None
    net: float | None
    readiness: Readiness


@dataclass(frozen=True, slots=True)
class Answer:
    """An independent, host-attested personal act of assent or refusal."""
    review: Review
    author: str
    basis: str
    at: datetime
    known_at: datetime
    choice: Literal["accept", "decline"]
    voluntary: bool | None

    def __post_init__(self) -> None:
        _key(self.basis)
        object.__setattr__(self, "at", _utc(self.at))
        object.__setattr__(self, "known_at", _utc(self.known_at))
        if (self.author != self.review.terms.author or not self.review.tick.at < self.at <= self.known_at
                or self.choice not in ("accept", "decline")
                or (self.voluntary is not None and type(self.voluntary) is not bool)):
            raise ValueError("need a later personal answer about this review")


@dataclass(frozen=True, slots=True)
class PrivatePromise:
    owner: str
    scope: str
    event: str
    aim: str
    basis: str
    at: datetime

    @property
    def beneficiary(self) -> str:
        return self.owner


@dataclass(frozen=True, slots=True)
class Report:
    status: Status
    wish: Wish | None
    review: Review | None = None
    answer: Answer | None = None
    decision: Tick | None = None
    promise: PrivatePromise | None = None


def _review(snapshot: Snapshot, terms: Terms, tick: Tick) -> Review:
    plan = terms.wish.prospect
    item = next((f for f in snapshot.choices if f.prospect == plan), None)
    if item is None or item.fact is not None:
        raise ValueError("need the exact pending prospect")
    target = item.formation
    trust = snapshot.evaluate().trust
    report = snapshot.standards

    def result(reason: Readiness, net: float | None = None) -> Review:
        return Review(terms, tick, target, report.current, snapshot.record, trust, net, reason)

    if target.intention is None or not report.active_intention or report.stance("pursuit") is False:
        return result("inactive")
    if plan.limit is None or plan.first.cost is None or plan.second.cost is None:
        return result("unknown")
    if max(plan.first.cost, plan.second.cost) > plan.limit:
        return result("unavailable")
    losses = projected_losses(plan, target)
    if losses is None:
        return result("unknown")
    other = plan.second if plan.first.aim == terms.wish.aim else plan.first
    if losses[terms.wish.aim] + EPS >= losses[other.aim]:
        return result("unaligned")
    if trust is None or terms.benefit is None or terms.burden is None or terms.cost is None:
        return result("unknown")
    net = trust * terms.benefit - (1 - trust) * terms.burden - terms.cost
    return result("tie" if abs(net) <= EPS else "favorable" if net > 0 else "unfavorable", net)


async def replay(engine: BrainEngine, source: Source, *, at: datetime, wish: Wish,
                 terms: Terms | None = None, answers: Iterable[Answer] = (),
                 forecasts: Iterable[Forecast] = (), positions: Iterable[Position] = ()) -> Report:
    """Reconstruct the decision at its original ticks, never from a later action."""
    cut = _utc(at)
    visible: set[Answer] = set()
    for row in answers:
        if not isinstance(row, Answer):
            raise ValueError("only an explicit private answer is admissible")
        if row.known_at < cut:
            visible.add(row)
    if len(visible) > 1:
        raise ValueError("conflicting answers for a single opportunity")
    answer = next(iter(visible), None)
    if wish.known_at >= cut:
        if answer or (terms and terms.known_at < cut):
            raise ValueError("cannot commit before a wish is available")
        return Report("pending", None)
    plan = wish.prospect
    scene = plan.scene
    estimates = tuple(f for f in forecasts if f.known_at < cut)
    views = tuple(p for p in positions if p.known_at < cut)
    used = source.reserved(cut)
    used.update(f.basis for f in estimates)
    used.update(p.basis for p in views)
    plans = {p for p in source.prospects if p.scene.event == scene.event and p.known_at < cut}
    if plans != {plan} or wish.basis in used:
        raise ValueError("need an independent wish and a unique prospect")
    if terms is None or terms.known_at >= cut:
        if answer:
            raise ValueError("answer without visible terms")
        return Report("pending", wish)
    if terms.wish != wish or terms.basis in used | {wish.basis}:
        raise ValueError("unrelated or repeated proposal")
    if answer and answer.basis in used | {wish.basis, terms.basis}:
        raise ValueError("reused basis for assent")

    clock: dict[datetime, Tick] = {}
    for pulse in source.ticks:
        if pulse.at < cut and clock.setdefault(pulse.at, pulse) != pulse:
            raise ValueError("conflicting triggers")
    ordered = sorted(clock.values(), key=lambda t: t.at)
    close = terms.close
    receipts = {o for o in source.observations if o.known_at < cut and o.case.act.event.event_id == scene.event}
    if len(receipts) > 1:
        raise ValueError("conflicting confirmations")
    if receipts:
        receipt, = receipts
        _check(scene, receipt.case)
        if receipt.case.act.event.at <= plan.known_at:
            raise ValueError("choice predates its forecast")
        close = min(close, receipt.case.act.event.at)

    def first(after: datetime) -> Tick | None:
        return next((t for t in ordered if after < t.at < close), None)

    async def snapshot(tick: Tick) -> Snapshot:
        return await capture(engine, source, outlook_basis=plan.outlook_basis, context=scene.context,
                             at=tick.at, forecasts=estimates, positions=views)

    waiting: Status = "expired" if close < cut else "pending"
    tick = first(terms.known_at)
    if tick is None or tick.trigger != "free":
        if answer:
            raise ValueError("answer without an independent review")
        return Report(waiting if tick is None else "not_free", wish)

    review = _review(await snapshot(tick), terms, tick)
    if answer is None:
        return Report("expired" if close < cut else "considered", wish, review)
    if answer.review != review:
        raise ValueError("answer does not match the reconstructed review")
    decision = first(answer.known_at)
    if decision is None:
        return Report(waiting, wish, review, answer)
    if decision.trigger != "free" or answer.voluntary is not True:
        return Report("not_free", wish, review, answer)
    current = _review(await snapshot(decision), terms, decision)
    if current != replace(review, tick=decision):
        return Report("stale", wish, review, answer)
    if answer.choice == "decline":
        return Report("declined", wish, review, answer, decision)
    if review.readiness != "favorable":
        return Report("not_ready", wish, review, answer)
    promise = PrivatePromise(wish.author, scene.study.scope, scene.event, wish.aim, answer.basis, decision.at)
    return Report("promised", wish, review, answer, decision, promise)
