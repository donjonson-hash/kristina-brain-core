"""A private, read-only association experiment. No text generation or execution capability."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import datetime
from random import Random
from typing import Literal

from ._source_read import current_source_read, dialogue_turn
from .clock import FixedClock
from .composition import Composition, Image, Key, _compose_image
from .engine import BrainEngine, _contact_gap
from .episodes import tags
from .expectations import _validate_ids
from .homeostasis import CognitiveRegime
from .image_feedback import Feedback
from .neuro import NeuromodulatorField
from .reading_change import _key
from .reflection import Decision
from .respite import advance
from .self_model import Practice, preview_self_model
from .state_store import SnapshotStore
from .thought_interest import Interest, compare_interest, topic
from .value_conflicts import Plan


@dataclass(frozen=True, slots=True)
class AspirationContext:
    """An optional practice to check, never a supplied preference."""
    partner_id: str
    context_id: str
    practice: Practice
    history: tuple[Decision, ...] = ()


@dataclass(frozen=True, slots=True)
class Budget:
    branches: int = 3
    depth: int = 3
    steps: int = 8
    milliseconds: int = 1500

    def __post_init__(self) -> None:
        for value, maximum in ((self.branches, 8), (self.depth, 4), (self.steps, 16), (self.milliseconds, 5000)):
            if type(value) is not int or not 0 <= value <= maximum:
                raise ValueError(f"expected an integer between 0 and {maximum}")


@dataclass(frozen=True, slots=True)
class Fragment:
    """A reference to a prior source, always retaining its original kind."""
    source_id: str
    kind: str
    author_id: str
    revision: int


@dataclass(frozen=True, slots=True)
class Wish:
    source_id: str
    plan: Plan


@dataclass(frozen=True, slots=True)
class Branch:
    fragments: tuple[Fragment, ...]
    origin: Literal["imagination"] = field(default="imagination", init=False)


@dataclass(frozen=True, slots=True)
class Preview:
    status: Literal["imagined", "quiet", "stopped", "timeout", "unavailable", "disabled"]
    seed: int
    branches: tuple[Branch, ...] = field(default=(), repr=False)
    wish: Wish | None = field(default=None, repr=False)
    steps: int = 0
    _owner: str = field(default="", repr=False)
    _rev: int = field(default=0, repr=False)
    _turn: int = field(default=0, repr=False)
    _at: datetime | None = field(default=None, repr=False)
    _session: object | None = field(default=None, repr=False, compare=False)
    interest: Interest | None = field(default=None, repr=False)
    composition: Composition | None = field(default=None, repr=False)
    feedback: Feedback | None = field(default=None, repr=False)

    async def is_current(self, brain: BrainEngine, scope_id: str, *, observer_id: str) -> bool:
        """Recheck before resolving private references in the host journal."""
        if (self.status != "imagined" or self._owner != _key(scope_id, observer_id)
                or self._session is not brain._imagination_session or brain.store is not brain._expectation_memory.store
                or self._at is None or brain.clock.now_utc() < self._at
                or not isinstance(brain.store, SnapshotStore)):
            return False
        async with brain.store.read_snapshot():
            reader = BrainEngine(brain.store, profile=brain.profile, clock=FixedClock(brain.clock.now_utc()))
            if (await reader.profile_for(scope_id)).daytime_recovery:
                local = await reader.homeostasis.load_state(scope_id)
                if local.resting_at(reader.clock.now_utc().timestamp()):
                    return False
            return await current_source_read(reader, scope_id, self._rev, self._turn)


@dataclass(frozen=True, slots=True)
class _Trace:
    ref: Fragment
    themes: frozenset[str]
    topic: str | None


def _compose(
    pool: tuple[_Trace, ...], roots: tuple[str, ...], budget: Budget, seed: int, steps: int,
) -> tuple[tuple[Branch, ...], int]:
    """Walk only the detached graph. No engine, callback or mutable world is reachable here."""
    rng = Random(seed)
    nodes = {t.ref.source_id: t for t in pool}
    starts = list(roots)
    rng.shuffle(starts)
    branches: list[Branch] = []
    used: set[frozenset[str]] = set()
    stack: list[tuple[str, ...]] = [(start,) for start in starts]
    while stack and steps < budget.steps and len(branches) < budget.branches:
        path = stack.pop()
        steps += 1
        if len(path) < budget.depth and steps < budget.steps:
            here = nodes[path[-1]]
            adjacent = [key for key, node in nodes.items() if key not in path and node.themes & here.themes]
            if adjacent:
                rng.shuffle(adjacent)
                stack.extend((*path, key) for key in adjacent)
                continue
        # Revisiting the same group in another order is one image, never independent evidence.
        identity = frozenset(path)
        if identity not in used:
            used.add(identity)
            branches.append(Branch(tuple(nodes[k].ref for k in path)))
    return tuple(branches), steps


class _IncompleteSelection(Exception):
    """A full attention window may have displaced an eligible competitor."""


async def _collect(
    reader: BrainEngine, scope: str, observer: str, cues: list[str], *, reset: int, internal: bool,
    chem: NeuromodulatorField, selective: bool = False,
) -> tuple[_Trace, ...]:
    # Internal attention can start with a feeling, a story, a prospective source
    # or the current scene. No topic word is supplied by the caller on a quiet tick.
    inferred = ["@creative"] if selective else ["@creative", "@emotional", "@prospective"]
    view = await reader._memory.recall(
        scope, cues=cues, routing=True, automatic=internal, limit=16, chem=chem,
        inferred=inferred if internal else None,
    )
    if selective and len(view["working"]) >= 16:
        raise _IncompleteSelection
    found: dict[str, Fragment] = {}
    for row in view["working"]:
        origin = row.get("origin")
        if (not origin or origin["observer_id"] != observer or origin["kind"] == "synthetic"
                or origin["revision"] <= reset
                or datetime.fromisoformat(origin["occurred_at"]) > reader.clock.now_utc()):
            continue
        zones = row["zones"]
        if ("associative" not in zones
                or (origin["kind"] in ("fiction", "dream") and "creative" not in zones)
                or (origin["kind"] in ("observed", "confirmed") and "semantic" not in zones)
                or (origin["kind"] == "statement" and "autobiographical" not in zones)):
            continue
        key = origin["source_id"]
        found[key] = Fragment(key, origin["kind"], origin["author_id"], origin["revision"])
    if not found:
        return ()
    # Only explicit thematic links may connect two sources. Private journal seals,
    # inferred routing labels and delivery identifiers are never association edges.
    entries = await reader.store.find_memory_entries(scope, (), source_ids=tuple(found), limit=len(found))
    labels = {e["source"]["source_id"]: e["cues"] for e in entries}
    return tuple(_Trace(t, frozenset(c for c in labels[k] if c.startswith("theme.")), topic(labels[k]))
                 for k, t in found.items() if k in labels)


# Only the fixed-clock interaction owns this cursor. It is never accepted from
# an application or shared with a different session, observer or revision.
_MAX_SOURCES = 8


@dataclass(frozen=True, slots=True, repr=False)
class _Trail:
    path: tuple[str, ...] = ()
    seen: frozenset[str] = frozenset()
    visits: tuple[str, ...] = ()
    images: frozenset[Key] = frozenset()

    def advance(self, view: Preview) -> tuple[_Trail | None, str]:
        if view.status != "imagined":
            return None, "ended" if view.status == "quiet" else view.status
        branch, = view.branches
        ids = tuple(f.source_id for f in branch.fragments)
        images = self.images
        if view.composition and view.composition.image:
            images |= {view.composition.image.key}
        if view.feedback:
            # Reuse the original graph edge as provenance. No new topic visit.
            return replace(self, images=images), "develop"
        visits = self.visits
        if view.interest and view.interest.selected and view.interest.selected.topic:
            visits += (view.interest.selected.topic,)
        if not self.path:
            return _Trail(ids, frozenset(ids), visits, images), "start"
        anchor, new = ids
        prefix = self.path[:self.path.index(anchor) + 1]
        return _Trail((*prefix, new), self.seen | {new}, visits, images), "extend" if prefix == self.path else "alternative"


async def _follow(
    reader: BrainEngine, scope: str, observer: str, trail: _Trail, reset: int,
    chem: NeuromodulatorField, budget: Budget,
) -> tuple[tuple[_Trace, ...] | None, int]:
    """Read current neighbours, preferring the tip before backtracking to a fork."""
    entries = await reader.store.find_memory_entries(scope, (), source_ids=trail.path, limit=len(trail.path))
    themes = {e["source"]["source_id"]: sorted(c for c in e["cues"] if c.startswith("theme.")) for e in entries}
    steps = 0
    for anchor in reversed(trail.path):
        # Leave two steps for an actual pair. Never emit a truncated repeat.
        labels = themes.get(anchor)
        if not labels:
            continue
        if steps + 3 > budget.steps:
            return None, steps
        steps += 1
        links = await _collect(reader, scope, observer, labels[:16], reset=reset, internal=False, chem=chem)
        pivot = next((t for t in links if t.ref.source_id == anchor), None)
        if pivot is None:
            continue
        fresh = [t for t in links if t.ref.source_id not in trail.seen and t.themes & pivot.themes]
        if fresh:
            return (pivot, *fresh), steps
    return (), steps


async def _select(
    reader: BrainEngine, scope: str, observer: str, trail: _Trail, reset: int, turn: int,
    chem: NeuromodulatorField, capacity: float,
) -> tuple[tuple[_Trace, ...], Interest]:
    """Compare the tip AND alternatives at earlier forks before committing to either."""
    if trail.path:
        entries = await reader.store.find_memory_entries(scope, (), source_ids=trail.path, limit=len(trail.path))
        pivots = tuple(reversed(trail.path))
        themes = {c for e in entries for c in e["cues"] if c.startswith("theme.")}
    else:
        # Only a creative image owned by this observer can open the thread.
        # Prior emotional observations supply evidence, never the starting image.
        roots = await _collect(reader, scope, observer, [], reset=reset, internal=True, chem=chem, selective=True)
        images = [t for t in roots if t.themes and t.ref.author_id == observer and t.ref.kind in ("fiction", "dream")]
        pivots = tuple(t.ref.source_id for t in images)
        themes = {c for t in images for c in t.themes}
    if not themes:
        return (), Interest("exhausted", capacity)
    if len(themes) > 16:
        return (), Interest("incomplete", capacity)
    links = await _collect(reader, scope, observer, sorted(themes), reset=reset, internal=False, chem=chem, selective=True)
    nodes = {t.ref.source_id: t for t in links if t.ref.author_id == observer}
    if not set(pivots).issubset(nodes):
        return (), Interest("incomplete", capacity)
    parents: dict[str, list[str]] = {}
    for key, candidate in nodes.items():
        if key in trail.seen or key in pivots:
            continue
        for pivot in pivots:
            if nodes[pivot].themes & candidate.themes:
                parents.setdefault(key, []).append(pivot)
    result = await compare_interest(
        reader, scope, observer, reset=reset, turn=turn, capacity=capacity, visits=trail.visits,
        candidates={key: nodes[key].topic for key in parents},
    )
    if result.selected is None:
        return (), result
    chosen = result.selected.source_id
    if not trail.path and len(parents[chosen]) != 1:
        return (), Interest("ambiguous", capacity, result.options)
    # On an existing path pivots run from the tip to the oldest fork.
    return (nodes[parents[chosen][0]], nodes[chosen]), result


async def preview_imagination(
    brain: BrainEngine, scope_id: str, *, observer_id: str, seed: int,
    cues: tuple[str, ...] = (), aspiration: AspirationContext | None = None,
    budget: Budget = Budget(), stop: asyncio.Event | None = None,
) -> Preview:
    """An explicit opportunity for a private association. No heartbeat, model call or write."""
    return await _preview(brain, scope_id, observer_id=observer_id, seed=seed, cues=cues,
                          aspiration=aspiration, budget=budget, stop=stop)


async def _preview(
    brain: BrainEngine, scope_id: str, *, observer_id: str, seed: int,
    aspiration: AspirationContext | None, budget: Budget, cues: tuple[str, ...] = (),
    stop: asyncio.Event | None = None, trail: _Trail | None = None, selective: bool = False,
    compose: bool = False, link: tuple[Preview, Feedback] | None = None,
    interest_only: bool = False, daytime_only: bool = False, preferred_details: frozenset[Image] = frozenset(),
) -> Preview:
    if not isinstance(scope_id, str) or not scope_id.strip() or type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("expected a scope and a non-negative 63-bit seed")
    _validate_ids(observer=observer_id)
    if not isinstance(cues, tuple) or len(cues) > 16:
        raise ValueError("expected a tuple of cues")
    query = tags(list(cues))
    if (stop and stop.is_set()) or not all((budget.branches, budget.depth, budget.steps, budget.milliseconds)):
        return Preview("stopped", seed)
    if not isinstance(brain.store, SnapshotStore):
        raise RuntimeError("imagination requires read_snapshot support")

    if trail is not None:
        if len(trail.seen) >= _MAX_SOURCES or (trail.path and (budget.depth < 2 or budget.steps < 3)):
            return Preview("stopped", seed)
        budget = Budget(1, min(2, budget.depth), budget.steps, budget.milliseconds)
    session = brain._imagination_session
    deadline = asyncio.timeout(budget.milliseconds / 1000)
    try:
        async with deadline:
            async with brain.store.read_snapshot():
                now = brain.clock.now_utc()
                reader = BrainEngine(brain.store, profile=brain.profile, clock=FixedClock(now))
                profile = await reader.profile_for(scope_id)
                if not profile.memory_routing:
                    return Preview("disabled", seed)
                state = await reader.store.get_expectation_state(scope_id) or {}
                owner = state.get("source_heads", {}).get("observer_id")
                if owner is None:
                    return Preview("quiet", seed)
                if owner != observer_id:
                    return Preview("unavailable", seed)
                rev, turn = int(state.get("rev", 0)), await dialogue_turn(reader, scope_id)
                reset = int(state.get("scene_cleared_at", 0))
                schedule = await reader.store.get_proactive_schedule(scope_id)
                fast = reader.emotions.project_state(
                    scope_id, await reader.store.load_fast_state(scope_id), at=now,
                    profile=profile, hours_since_contact=_contact_gap(schedule, now),
                )
                if daytime_only and fast["is_night"]:
                    return Preview("quiet", seed)
                modes = await reader.modes.snapshot_readonly(scope_id, at=now, custom_specs=profile.custom_modes)
                chem = NeuromodulatorField.from_brain_state(fast, modes, is_quiet_hours=bool(fast["is_night"]))
                local = await reader.homeostasis.load_state(scope_id)
                if profile.daytime_recovery:
                    if local.resting_at(now.timestamp()):
                        return Preview("quiet", seed)
                    advance(local, now, quiet=bool(fast["is_night"]))
                signals = reader.homeostasis.signals_from_state(local, chem.to_dict())
                chem = chem.with_homeostasis(
                    v_cognitive=local.energy.v_cognitive, v_plasticity=local.energy.v_plasticity,
                )
                if signals["regime"] not in (CognitiveRegime.FULL_AGENCY, CognitiveRegime.ECONOMY_FOCUS):
                    return Preview("quiet", seed)
                if signals["regime"] == CognitiveRegime.ECONOMY_FOCUS:
                    budget = Budget(1, min(2, budget.depth), min(4, budget.steps), budget.milliseconds)
                starts: tuple[str, ...]
                interest = None
                composition = None
                if selective and trail is not None:
                    if budget.steps < 4 or budget.depth < 2:
                        return Preview("stopped", seed)
                    capacity = float(fast["state"]["curiosity"]) * local.energy.v_cognitive * max(0.0, 1 - local.pressure)
                    try:
                        pair, interest = await _select(reader, scope_id, observer_id, trail, reset, turn, chem, capacity)
                    except _IncompleteSelection:
                        return Preview("unavailable", seed, interest=Interest("incomplete", capacity))
                    steps = 2
                    if not pair and link and interest.reason in ("exhausted", "insufficient"):
                        # A supported ordinary association always has priority. A
                        # private continuation cannot resolve a tie or repair missing data.
                        parent, feedback = link
                        assert parent.composition and parent.composition.image
                        original = parent.composition.image
                        if budget.steps < 6:
                            feedback = replace(feedback, reason="budget")
                        if feedback.reason != "continue":
                            return Preview("quiet", seed, steps=steps, interest=interest, feedback=feedback)
                        result = await _compose_image(
                            reader, scope_id, observer_id, anchor=original.place.source_id,
                            reset=reset, turn=turn, seen=trail.images, seed=seed,
                            keep=original.activity if feedback.change == "detail" else original.detail,
                        )
                        if result.image is None:
                            return Preview("unavailable" if result.status == "incomplete" else "quiet", seed,
                                           steps=4, interest=interest, composition=result,
                                           feedback=replace(feedback, reason="material"))
                        return Preview("imagined", seed, parent.branches, None, 6, _key(scope_id, observer_id),
                                       rev, turn, now, session, interest, result, feedback)
                    if not pair:
                        status: Literal["unavailable", "quiet"] = "unavailable" if interest.reason == "incomplete" else "quiet"
                        return Preview(status, seed, steps=steps, interest=interest)
                    if interest_only:
                        # Read the winning topic without composing or rating a prospective image.
                        return Preview("quiet", seed, steps=steps, interest=interest)
                    pool = {trace.ref.source_id: trace for trace in pair}
                    starts = (pair[0].ref.source_id,)
                    if compose:
                        # Two steps are reserved for the association itself. A
                        # separate journal scan and composition cost two more.
                        if steps + 4 > budget.steps:
                            composition = Composition("budget")
                        else:
                            steps += 2
                            composition = await _compose_image(
                                reader, scope_id, observer_id, anchor=pair[1].ref.source_id,
                                reset=reset, turn=turn, seen=trail.images, seed=seed,
                                preferred_details=preferred_details,
                            )
                elif trail and trail.path:
                    neighbours, steps = await _follow(reader, scope_id, observer_id, trail, reset, chem, budget)
                    if not neighbours:
                        return Preview("stopped" if neighbours is None else "quiet", seed, steps=steps)
                    pool = {trace.ref.source_id: trace for trace in neighbours}
                    starts = (neighbours[0].ref.source_id,)
                else:
                    roots = await _collect(reader, scope_id, observer_id, query, reset=reset, internal=not query, chem=chem)
                    if stop and stop.is_set():
                        return Preview("stopped", seed)
                    if not roots:
                        return Preview("quiet", seed)
                    pool = {trace.ref.source_id: trace for trace in roots}
                    starts = tuple(pool)
                    steps = 0
                    for _ in range(1, budget.depth):
                        themes = sorted({theme for trace in roots for theme in trace.themes})[:16]
                        if not themes or steps + 1 >= budget.steps or (stop and stop.is_set()):
                            break
                        steps += 1
                        links = await _collect(reader, scope_id, observer_id, themes, reset=reset, internal=False, chem=chem)
                        roots = tuple(t for t in links if t.ref.source_id not in pool)
                        if not roots:
                            break
                        pool.update((t.ref.source_id, t) for t in roots)
                wish = None
                if aspiration and not (stop and stop.is_set()):
                    model = await preview_self_model(
                        reader, scope_id, observer_id=observer_id, partner_id=aspiration.partner_id,
                        context_id=aspiration.context_id, practice=aspiration.practice, history=aspiration.history,
                    )
                    if model.status != "ok":
                        return Preview("unavailable", seed)
                    desire = model.desired
                    if desire and desire.value is not None and desire.source in pool:
                        plan = aspiration.practice.doing if desire.value else aspiration.practice.skipping
                        wish = Wish(desire.source, plan)
            if stop and stop.is_set():
                return Preview("stopped", seed)
            branches, used = _compose(tuple(pool.values()), starts, budget, seed, steps)
            if wish and not any(r.source_id == wish.source_id for b in branches for r in b.fragments):
                wish = None
            await asyncio.sleep(0)
            if stop and stop.is_set():
                return Preview("stopped", seed)
            return Preview("imagined", seed, branches, wish, used, _key(scope_id, observer_id), rev, turn, now, session,
                           interest, composition)
    except TimeoutError:
        if not deadline.expired():
            raise
        return Preview("timeout", seed)
