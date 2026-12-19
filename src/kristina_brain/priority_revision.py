"""Read-only, relationship-specific revisions of one evidenced priority at a time."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal, cast

from .authoring import Row, _before, _values
from .authoring_ru import _clean
from .clarification import _observed
from .expectations import _validate_ids
from .reading_change import _eligible, _key
from .reflection import _GROUP, Decision, Effects, PriorityTrace, _sources, review_decision
from .value_conflicts import VALUES, Edge, Plan, Situation, ValuePreview, _compare, preview_value_conflict

if TYPE_CHECKING:
    from .engine import BrainEngine

Mode = Literal["keep", "reverse", "release", "withdraw"]
_TAG, _MODE, _SEAL = "pr1.g.", "pr1.m.", "pr1.s."
_LIMIT = 64
_NAMES = dict(zip(VALUES, ("самостоятельность", "честность", "забота", "близость"), strict=True))
_GEN = dict(zip(VALUES, ("самостоятельности", "честности", "заботы", "близости"), strict=True))


def _order(edges: tuple[Edge, ...], pair: Edge, mode: Mode) -> tuple[Edge, ...]:
    if mode == "release":
        return tuple(e for e in edges if e != pair)
    if mode == "reverse":
        return tuple((b, a) if (a, b) == pair else (a, b) for a, b in edges)
    return edges


@dataclass(frozen=True, slots=True)
class Conflict:
    scene: str
    chosen: Plan
    observed: Effects
    sources: tuple[str, ...]
    decision_key: str


@dataclass(frozen=True, slots=True)
class Statement:
    mode: Mode
    source: str


@dataclass(frozen=True, slots=True)
class PriorityView:
    status: str
    group: str
    scene_key: str
    revision: int
    turn: int
    grounds: tuple[str, ...] = ()
    original: tuple[Edge, ...] = ()
    active: tuple[Edge, ...] = ()
    before: tuple[Plan, ...] = ()
    possible: tuple[Plan, ...] = ()
    pair: Edge | None = None
    priority_sources: tuple[str, ...] = ()
    conflicts: tuple[Conflict, ...] = ()
    statements: tuple[Statement, ...] = ()
    question: str | None = None
    reversed_options: tuple[Plan, ...] = ()
    released_options: tuple[Plan, ...] = ()

    @property
    def recommended(self) -> Plan | None:
        return self.possible[0] if self.status == "ok" and len(self.possible) == 1 else None

    def _seal(self, scope: str, mode: Mode, delivery: str, turn: int) -> str:
        data = [self.group, delivery, turn, mode, self.pair, self.original, self.grounds, self.priority_sources,
                [asdict(e) for e in self.conflicts], [asdict(s) for s in self.statements]]
        return _key(scope, json.dumps(data, sort_keys=True))

    def delivery_cues(self, scope_id: str, *, delivery_id: str, text: str) -> list[str]:
        """For a freshly checked view and an actual first-person reply only."""
        _validate_ids(delivery_id=delivery_id)
        if self.status != "ok" or not self.pair:
            return []
        a, b = self.pair
        forms: dict[Mode, str] = {}
        if self.question:
            forms = {
                "keep": f"в этой ситуации для меня {_NAMES[a]} важнее {_GEN[b]}",
                "reverse": f"в этой ситуации для меня {_NAMES[b]} важнее {_GEN[a]}",
                "release": "в этой ситуации я не ставлю одну из этих ценностей выше другой",
            }
        elif self.statements and self.statements[-1].mode in ("reverse", "release"):
            forms["withdraw"] = "я отменяю это решение о приоритетах"
        for mode, line in forms.items():
            if _clean(text).removesuffix(".") == line:
                return [_TAG + self.group, _MODE + mode, _SEAL + self._seal(scope_id, mode, delivery_id, self.turn)]
        return []

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str,
        context_id: str, history: tuple[Decision, ...], scene_id: str, situation: Situation,
    ) -> bool:
        return self.status == "ok" and self == await preview_priority(
            brain, scope_id, observer_id=observer_id, partner_id=partner_id, context_id=context_id,
            history=history, scene_id=scene_id, situation=situation,
        )


async def _evidence(
    brain: BrainEngine, scope: str, base: PriorityView, decisions: tuple[Decision, ...],
    until: datetime, before: int,
) -> PriorityView:
    """Replay the latest pair as of the first response, not as of an unrelated later decision."""
    if len(decisions) < 2:
        return base
    a, b = decisions[-2:]
    if a.scene_id == b.scene_id:
        return base
    common = set(base.original)
    episodes = []
    days = set()
    previous_end = None
    for d, stop in ((a, b.turn + 1), (b, before)):
        if d.grounds != base.grounds or d.priorities != base.original:
            return replace(base, status="basis_changed")
        r = await review_decision(brain, scope, d)
        if r.status == "unexecuted":
            return base
        if r.status != "ok" or not r.appraisal:
            return replace(base, status="unverified")
        if r.appraisal.unknown or len(r.appraisal.losses) != 1:
            return base
        act = await brain.store.get_memory_entry(scope, r.sources[1])
        last = await brain.store.get_memory_entry(scope, r.sources[-1])
        if not act or not last:
            return replace(base, status="unverified")
        when = datetime.fromisoformat(act["source"]["occurred_at"]).astimezone(UTC)
        end = datetime.fromisoformat(last["source"]["occurred_at"])
        if end > until or last["source"]["revision"] >= stop:
            return replace(base, status="unverified")
        if previous_end:
            choice = await brain.store.get_memory_entry(scope, r.sources[0])
            if not choice or not _before(previous_end, choice["source"]):
                return replace(base, status="unverified")
        previous_end = last["source"]
        if when <= until - timedelta(days=30):
            return base
        days.add(when.date())
        # A tension already requires the original rule to have changed the winning plan.
        common.intersection_update(r.tensions)
        episodes.append(Conflict(d.scene_id, d.plan, r.observed, r.sources, r.decision_key))
    if len(days) != 2 or len(common) != 1:
        return base
    return replace(base, pair=common.pop(), conflicts=tuple(episodes))


async def _read(
    brain: BrainEngine, scope: str, observer: str, history: tuple[Decision, ...],
    scene: ValuePreview, situation: Situation, blank: PriorityView,
) -> PriorityView:
    bad = replace(blank, status="unverified")
    choices = await brain.store.find_memory_entries(scope, [_GROUP + blank.group], limit=_LIMIT + 1)
    replies = await brain.store.find_memory_entries(scope, [_TAG + blank.group], limit=3)
    if len(choices) > _LIMIT or len(replies) > 2:
        return replace(blank, status="incomplete")
    if len(choices) != len(history):
        return replace(blank, status="incomplete")
    now = brain.clock.now_utc()
    choices.sort(key=lambda r: r["source"]["revision"])
    replies.sort(key=lambda r: r["source"]["revision"])
    ordered = tuple(sorted(history, key=lambda d: d.turn))
    for row, d in zip(choices, ordered, strict=True):
        s = row["source"]
        if (s["delivery_id"] != d.delivery_id or s["revision"] != d.turn + 1 or not _eligible(row, observer)
                or not set(d.delivery_cues(scope)) <= set(row["cues"])
                or datetime.fromisoformat(s["occurred_at"]) > now):
            return bad
    timeline = sorted((r["source"] for r in choices + replies), key=lambda s: s["revision"])
    if any(not _before(left, right) for left, right in zip(timeline, timeline[1:], strict=False)):
        return bad
    edges = tuple((b.higher, b.lower) for b in scene.basis if b.lower is not None)
    base = replace(blank, grounds=_sources(scene), original=edges, active=edges,
                   before=scene.result.possible, possible=scene.result.possible)
    cutoff, until = base.turn + 1, now
    if replies:
        first = replies[0]["source"]
        cutoff, until = first["revision"], datetime.fromisoformat(first["occurred_at"])
    prior = tuple(d for d in ordered if d.turn + 1 < cutoff)
    view = await _evidence(brain, scope, base, prior, until, cutoff)
    if view.status != "ok":
        return replace(blank, status=view.status)
    if not view.pair:
        return bad if replies else base
    pair = view.pair
    reverse = _compare(situation, _order(edges, pair, "reverse"))
    release = _compare(situation, _order(edges, pair, "release"))
    if reverse.status != "ok" or release.status != "ok":
        return replace(blank, status="inconsistent")
    origins = tuple(sorted({source.source_id for b in scene.basis if (b.higher, b.lower) == pair
                            for g in b.grounds for source in (g.statement, g.experience) if source}))
    view = replace(view, priority_sources=origins, reversed_options=reverse.possible, released_options=release.possible)
    if not replies:
        if (scene.result.recommended and reverse.recommended
                and reverse.recommended != scene.result.recommended):
            a, b = pair
            return replace(view, question=f"Что для меня сейчас важнее — {_NAMES[a]} или {_NAMES[b]}?")
        return view
    previous = None
    for row in replies:
        s = row["source"]
        modes = _values(row, _MODE)
        if (not _eligible(row, observer) or _values(row, _TAG) != {view.group}
                or len(modes) != 1 or datetime.fromisoformat(s["occurred_at"]) > now
                or (previous and not _before(previous, s))):
            return bad
        mode = cast(Mode, modes.pop())
        if previous:
            if mode != "withdraw" or view.statements[-1].mode not in ("reverse", "release"):
                return bad
        elif mode not in ("keep", "reverse", "release"):
            return bad
        if _values(row, _SEAL) != {view._seal(scope, mode, s["delivery_id"], s["revision"] - 1)}:
            return bad
        active = _order(edges, pair, mode)
        view = replace(view, active=active, possible=_compare(situation, active).possible,
                       statements=(*view.statements, Statement(mode, s["source_id"])))
        previous = s
    return view


async def preview_priority(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str,
    context_id: str, history: tuple[Decision, ...], scene_id: str, situation: Situation,
) -> PriorityView:
    """Rank a fresh scene without modifying global priorities, sending a reply or selecting an action."""
    _validate_ids(observer=observer_id, partner=partner_id, context=context_id, scene=scene_id)
    if observer_id == partner_id:
        raise ValueError("expected distinct participants")
    group = _key(scope_id, "/".join((observer_id, partner_id, context_id)))
    scene = await preview_value_conflict(
        brain, scope_id, observer_id=observer_id, scene_id=scene_id, situation=situation,
    )
    blank = PriorityView(scene.result.status, group, scene.binding, scene.revision, scene.turn)
    if scene.result.status != "ok":
        return blank
    if len(history) > _LIMIT:
        return replace(blank, status="incomplete")
    if any(d.scope_key != _key(scope_id, "reflection") or d.group(scope_id) != group
           or d.scene_id == scene_id for d in history):
        return replace(blank, status="unverified")
    view = await _read(brain, scope_id, observer_id, history, scene, situation, blank)
    if not await scene.is_current(brain, scope_id, observer_id=observer_id, scene_id=scene_id, situation=situation):
        return replace(blank, status="stale")
    return view


async def _source_binding(
    brain: BrainEngine, scope: str, d: Decision, trace: PriorityTrace, sent: Row | None = None,
) -> str | None:
    """Recheck the original inputs. Later changes of position cannot rewrite an earlier decision."""
    group = d.group(scope)
    if trace.version != 1 or (trace.pair is not None and trace.pair not in trace.original):
        return None
    active = trace.original
    if trace.statements:
        if trace.pair is None or len(trace.conflict_sources) != 2:
            return None
        active = _order(active, trace.pair, cast(Mode, trace.statements[-1][0]))
    if active != d.priorities or not set(trace.priority_sources) <= set(d.grounds):
        return None

    # Bind stable source data and its cues, never a mutable interpretation or a new ranking.
    conflicts = tuple(source for episode in trace.conflict_sources for source in episode)
    origins = (*d.grounds, *conflicts, *(source for _, source in trace.statements))
    rows = await brain.store.find_memory_entries(scope, (), source_ids=origins, limit=len(origins))
    if len(rows) != len(origins):
        return None
    by_id = {row["source"]["source_id"]: row for row in rows}
    observations = {source for episode in trace.conflict_sources for source in episode[1:]}
    for source in origins:
        row = by_id[source]
        entry = row["source"]
        if entry["revision"] > d.turn or (sent and not _before(entry, sent)):
            return None
        if source in observations:
            if not _observed(row, d.observer_id, d.partner_id):
                return None
        elif not _eligible(row, d.observer_id):
            return None
    for mode, source in trace.statements:
        if _values(by_id[source], _MODE) != {mode} or _values(by_id[source], _TAG) != {group}:
            return None
    data = [
        d.model_dump(exclude={"priority_trace"}), trace.model_dump(exclude={"source_binding"}),
        [(by_id[k]["source"], sorted(by_id[k]["cues"])) for k in origins],
    ]
    return _key(scope, json.dumps(data, sort_keys=True))


async def _attach_trace(brain: BrainEngine, scope: str, decision: Decision, priority: PriorityView) -> Decision:
    trace = PriorityTrace(
        original=priority.original, pair=priority.pair, priority_sources=priority.priority_sources,
        conflict_sources=tuple(c.sources for c in priority.conflicts),
        statements=tuple((s.mode, s.source) for s in priority.statements),
    )
    binding = await _source_binding(brain, scope, decision, trace)
    if binding is None:
        raise ValueError("missing or invalid sources for the local priority")
    return decision.model_copy(update={"priority_trace": trace.model_copy(update={"source_binding": binding})})


async def _verify_trace(brain: BrainEngine, scope: str, decision: Decision, sent: Row | None = None) -> bool:
    trace = decision.priority_trace
    return trace is not None and trace.source_binding == await _source_binding(brain, scope, decision, trace, sent)
