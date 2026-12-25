"""Observer-local, topic-specific synaptic sensitivity in one private paired replay."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from itertools import groupby
from typing import Literal

from .affect_circuit import Frame, Probe, Stimulus, Traces, Vector, _probe, _replay
from .affect_contour import Binding
from .engine import BrainEngine
from .reappraisal import Mark, at_time
from .recall_agents import Catalog, Comparison, Packet, Read, Reference, Request, consider

VERSION = "relationship-plasticity-2"


@dataclass(frozen=True, slots=True)
class Rating:
    """Bind the private numerical reading to its observer, partner and exact original."""

    ref: Reference
    mark: Mark

    def __post_init__(self) -> None:
        ref = Reference.model_validate(self.ref)
        if not isinstance(self.mark, Mark):
            raise ValueError("expected a private reading")
        note = self.mark.note
        if (self.mark.scope, note.source_id, note.source_revision) != (
            ref.thread.scope,
            ref.source.source_id,
            ref.revision,
        ) or self.mark.known_at < ref.source.occurred_at:
            raise ValueError("rating belongs to another event")


@dataclass(frozen=True, slots=True)
class Evidence:
    source_id: str
    event_id: str
    version: int
    trust: int
    basis: str | None
    occurred_at: datetime
    known_at: datetime


@dataclass(frozen=True, slots=True)
class Moment:
    """Concurrent events share the same context. Times are original occurrence times."""

    at: datetime
    events: tuple[str, ...]
    positive_mass: float
    negative_mass: float
    positive_increment: float
    negative_increment: float
    traces: Traces


def _bounded(mass: float) -> float:
    return mass / (2 + mass)


def _timeline(ordered: tuple[Evidence, ...]) -> tuple[Moment, ...]:
    # Sum integer rating points before normalizing. Tie order has no numerical effect.
    plus = minus = 0
    positive = negative = 0.0
    moments = []
    for at, rows in groupby(ordered, key=lambda e: e.occurred_at):
        batch = tuple(rows)
        p = sum(max(0, e.trust - 5) for e in batch)
        n = sum(max(0, 5 - e.trust) for e in batch)
        # A contrasting past can increase the impact of NEW evidence only.
        dp = (p / 5) * (1 + _bounded(minus / 5))
        dn = (n / 5) * (1 + _bounded(plus / 5))
        plus += p
        minus += n
        positive += dp
        negative += dn
        moments.append(
            Moment(
                at,
                tuple(e.event_id for e in batch),
                p / 5,
                n / 5,
                dp,
                dn,
                Traces(_bounded(positive), _bounded(negative)),
            )
        )
    return tuple(moments)


@dataclass(frozen=True, slots=True)
class Profile:
    status: Literal["ready", "unrated", "incomplete", "conflict", "stale", "timeout", "error"]
    evidence: tuple[Evidence, ...] = ()
    timeline: tuple[Moment, ...] = field(init=False)

    def __post_init__(self) -> None:
        # Identifiers only stabilize the presentation within a simultaneous batch.
        ordered = tuple(sorted(self.evidence, key=lambda e: (e.occurred_at, e.event_id)))
        if len({e.event_id for e in ordered}) != len(ordered):
            raise ValueError("one event cannot be counted twice")
        object.__setattr__(self, "evidence", ordered)
        object.__setattr__(self, "timeline", _timeline(ordered))

    @property
    def traces(self) -> Traces:
        return self.timeline[-1].traces if self.timeline else Traces()

    @property
    def sensitivity(self) -> float:
        """Legacy signed control only, never used to choose the v2 weights."""
        return math.fsum((e.trust - 5) / 5 for e in self.evidence) / (2 + len(self.evidence))


@dataclass(frozen=True, slots=True)
class Contrast:
    profile: Profile
    recall: Comparison
    control: Frame
    adjusted: Frame
    informed: Probe
    signed_control: Frame


async def _estimate(engine: BrainEngine, memory: Comparison, ratings: tuple[Rating, ...]) -> Profile:
    packet = memory.memory
    q = packet.request
    pair = q.thread
    if packet.status in ("timeout", "stale", "error"):
        return Profile(packet.status)
    if packet.status not in ("complete", "no_match") or packet.excluded:
        return Profile("incomplete")
    chosen = {r.candidate.sid: r.candidate.link for r in packet.selected}
    by_source: dict[str, list[Mark]] = {}
    wanted: set[str] = set()
    for rating in ratings:
        src = rating.ref.source
        if src.kind not in ("observed", "confirmed"):
            continue
        if src.event_id == q.event_id:
            raise ValueError("current event reused as evidence")
        if rating.mark.topic == q.goal:
            wanted.add(src.source_id)
        if src.source_id in chosen and chosen[src.source_id].ref != rating.ref:
            return Profile("stale")
        by_source.setdefault(src.source_id, []).append(rating.mark)
    # A short list must never silently convert mixed history into one-sided history.
    if not wanted.issubset(chosen):
        return Profile("incomplete")
    blocked: set[str] = set()
    for sid, link in chosen.items():
        if link.conflicts or link.replaces:
            blocked.add(sid)
            blocked.update(link.conflicts)
            if link.replaces:
                blocked.add(link.replaces)
    evidence: list[Evidence] = []
    used: set[str] = set()
    for sid in sorted(wanted):
        link = chosen[sid]
        if link.registered >= q.at:
            return Profile("incomplete")
        view = await at_time(
            engine,
            scope=pair.scope,
            observer=pair.observer,
            recipient=pair.recipient,
            source_id=sid,
            at=q.at,
            marks=by_source[sid],
        )
        if view is None or view.source != link.ref.source:
            return Profile("stale")
        if view.status == "unrated":
            return Profile("incomplete")
        if not view.record or view.record.topic != q.goal:
            continue
        trust = view.record.sample.ratings.trust
        if trust is None:
            continue
        basis_id = view.basis.source_id if view.basis else None
        ids = {sid}
        known = max(link.registered, view.record.recorded_at)
        if view.basis:
            support = chosen.get(view.basis.source_id)
            if (
                not support
                or support.ref.source != view.basis
                or support.registered >= q.at
                or view.basis.kind not in ("observed", "confirmed")
            ):
                return Profile("incomplete")
            known = max(known, support.registered)
            ids.add(view.basis.source_id)
        if ids & (blocked | used):
            return Profile("conflict")
        used.update(ids)
        evidence.append(
            Evidence(
                sid,
                view.source.event_id,
                view.version,
                trust,
                basis_id,
                view.source.occurred_at,
                known,
            )
        )
    return Profile("ready", tuple(evidence)) if evidence else Profile("unrated")


async def compare(
    engine: BrainEngine,
    items: Iterable[Stimulus],
    *,
    request: Request,
    catalog: Catalog,
    read: Read,
    ratings: Iterable[Rating],
    start: datetime,
    initial: Vector,
    baseline: Vector,
    threshold: float = 0.62,
    initial_modes: Vector | None = None,
) -> Contrast:
    """Freeze recall once. Recompute the last event from identical inputs, not from its own output."""
    q = Request.model_validate(request)
    if not q.goal:
        raise ValueError("an explicit topic is required")
    pair = q.thread
    ledger = tuple(items)
    annotations = tuple(r for r in ratings if r.mark.known_at < q.at)
    if any(r.ref.thread != pair for r in annotations):
        raise ValueError("mixed relationships")
    if not ledger:
        raise ValueError("expected a target event")
    initial, baseline = dict(initial), dict(baseline)
    if initial_modes is not None:
        initial_modes = dict(initial_modes)

    def run(sensitivity: float | Traces) -> Frame:
        return _replay(
            ledger,
            scope=pair.scope,
            observer=pair.observer,
            recipient=pair.recipient,
            start=start,
            initial=initial,
            baseline=baseline,
            initial_modes=initial_modes,
            threshold=threshold,
            target_event=q.event_id,
            sensitivity=sensitivity,
        )[-1]

    control = run(0.0)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + q.timeout_ms / 1000
    memory = await consider(control, q, catalog, read, engine.store)
    try:
        async with asyncio.timeout_at(deadline):
            try:
                profile = await _estimate(engine, memory, annotations)
            except (ValueError, KeyError):
                profile = Profile("conflict")
            current = await engine.store.get_expectation_state(pair.scope) or {}
            if current.get("rev", 0) != q.revision:
                profile = Profile("stale")
        if loop.time() >= deadline:
            profile = Profile("timeout")
    except TimeoutError:
        profile = Profile("timeout")
    except Exception:
        profile = Profile("error")
    if profile.status in ("timeout", "stale", "error"):
        # Never carry a ready-question bonus or private fragments past a failed final check.
        memory = Comparison(Packet(q, profile.status), memory.control, memory.control, ())
    signed_control = run(profile.sensitivity) if profile.sensitivity else control
    adjusted = run(profile.traces) if profile.traces != Traces() else control
    informed = _probe(
        adjusted.axes,
        adjusted.cells,
        Binding(pair.observer, pair.recipient, threshold),
        adjusted.stimulus.step,
        stimulated=True,
        remembered_question=bool(memory.grounds),
    )
    return Contrast(profile, memory, control, adjusted, informed, signed_control)
