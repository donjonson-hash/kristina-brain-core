"""Cross-relationship evidence for a value, kept apart from the persona and its goals."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, timedelta
from itertools import combinations
from typing import TYPE_CHECKING, Literal

from .authoring import _before, _values
from .authoring_ru import _clean
from .expectations import _validate_ids
from .reading_change import _eligible, _key
from .reflection import _ROLE, Decision, Effects, review_decision
from .value_conflicts import VALUES

if TYPE_CHECKING:
    from .engine import BrainEngine

Signal = Literal["pending", "insufficient", "challenged", "mixed", "short", "local", "cost_unproven", "candidate"]
Finding = Literal["support", "counter", "pending"]
_TAG, _MODE, _SEAL = "tn1.o.", "tn1.m.", "tn1.s."
_LIMIT = 64
_RU = dict(zip(VALUES, ("самостоятельность", "честность", "заботу", "близость"), strict=True))


@dataclass(frozen=True, slots=True)
class Day:
    day: date
    partner: str
    context: str
    finding: Finding
    cost: str | None = None
    scene: str = ""
    sources: tuple[str, ...] = ()


def assess(days: tuple[Day, ...]) -> Signal:
    """At most five distinct, chronological opportunity days for one value."""
    if len(days) > 5 or any(a.day >= b.day for a, b in zip(days, days[1:], strict=False)):
        raise ValueError("expected up to five strictly increasing dates")
    if any(d.finding == "pending" for d in days):
        return "pending"
    if len(days) < 4:
        return "insufficient"
    if days[-1].finding == "counter":
        return "challenged"
    support = [d for d in days if d.finding == "support"]
    if len(support) < 4:
        return "mixed"
    if (support[-1].day - support[0].day).days < 14:
        return "short"
    diverse = False
    for group in combinations(support, 3):
        if len({d.partner for d in group}) == len({d.context for d in group}) == 3:
            diverse = True
            if len({d.cost for d in group if d.cost}) >= 2:
                return "candidate"
    return "cost_unproven" if diverse else "local"


@dataclass(frozen=True, slots=True)
class Response:
    mode: str
    source: str
    evidence: tuple[Day, ...]


@dataclass(frozen=True, slots=True)
class Tendency:
    value: str
    signal: Signal
    days: tuple[Day, ...]
    responses: tuple[Response, ...] = ()

    @property
    def question(self) -> str | None:
        if self.signal != "candidate" or self.responses:
            return None
        return f"Хочу ли я и дальше выбирать {_RU[self.value]}, даже когда мне это чего-то стоит?"


def _seal(scope: str, observer: str, turn: int, delivery: str, mode: str, item: Tendency) -> str:
    return _key(scope, json.dumps([observer, turn, delivery, mode, asdict(item)], sort_keys=True, default=str))


@dataclass(frozen=True, slots=True)
class Portrait:
    status: str
    scope_key: str
    observer: str
    revision: int
    turn: int
    tendencies: tuple[Tendency, ...] = ()
    unexecuted: tuple[str, ...] = ()

    def delivery_cues(self, scope_id: str, *, delivery_id: str, text: str) -> list[str]:
        """Only an actual delivered response may express a preference about a pattern."""
        _validate_ids(delivery_id=delivery_id)
        if self.status != "ok" or self.scope_key != _key(scope_id, "tendencies"):
            return []
        for item in self.tendencies:
            value = _RU[item.value]
            forms = {}
            if item.question:
                forms = {"keep": f"я хочу и дальше выбирать {value}",
                         "decline": f"я не хочу считать {value} своей чертой"}
            elif item.responses and item.responses[-1].mode == "keep":
                forms = {"withdraw": f"я отменяю свое решение и дальше выбирать {value}"}
            for mode, phrase in forms.items():
                if _clean(text).removesuffix(".") == phrase:
                    return [_TAG + _key(scope_id, self.observer), _MODE + item.value + "." + mode,
                            _SEAL + _seal(scope_id, self.observer, self.turn, delivery_id, mode, item)]
        return []

    async def is_current(self, brain: BrainEngine, scope_id: str, *, history: tuple[Decision, ...]) -> bool:
        return self.status == "ok" and self == await discover_tendencies(
            brain, scope_id, observer_id=self.observer, history=history,
        )


@dataclass(frozen=True, slots=True)
class _Act:
    ticket: Decision
    when: datetime
    completed: datetime
    last_revision: int
    observed: Effects
    sources: tuple[str, ...]


def _day(act: _Act, i: int) -> Day | None:
    d = act.ticket
    plans = (d.forecast, *(effects for _, effects in d.alternatives))
    signs = {p[i] for p in plans}
    if not ({1, -1} <= signs or (None in signs and len(plans) >= 2)):
        return None
    day = Day(act.when.date(), d.partner_id, d.context_id, "pending", scene=d.scene_id, sources=act.sources)
    if any(None in p for p in plans):
        return day
    # Compare opposing forecasts. A third plan protecting both removes that trade-off.
    rivals = [j for j in range(len(VALUES)) if i != j
              and any(p[i] == 1 and p[j] == -1 for p in plans)
              and any(p[i] == -1 and p[j] == 1 for p in plans)
              and all(p[j] == -1 for p in plans if p[i] == 1)]
    if not rivals:
        return None
    if None in act.observed:
        return day
    if d.forecast[i] != 1 or act.observed[i] != 1:
        return replace(day, finding="counter")
    losses = [VALUES[j] for j in rivals if act.observed[j] == -1]
    return replace(day, finding="support", cost=losses[0] if len(losses) == 1 else None)


def _window(acts: list[_Act], value: str, now: datetime) -> Tendency:
    # A busy day cannot outvote a counterexample or an unresolved observation.
    by_day: dict[date, Day] = {}
    for act in acts:
        if act.when <= now - timedelta(days=90):
            continue
        sample = _day(act, VALUES.index(value))
        if sample is None:
            continue
        rank = {"support": 0, "counter": 1, "pending": 2}
        earlier = by_day.get(sample.day)
        if earlier is None or rank[sample.finding] > rank[earlier.finding]:
            by_day[sample.day] = sample
    days = tuple(by_day[k] for k in sorted(by_day)[-5:])
    return Tendency(value, assess(days), days)


async def _read(
    brain: BrainEngine, scope: str, blank: Portrait, history: tuple[Decision, ...], now: datetime,
) -> Portrait:
    bad = replace(blank, status="unverified")
    missing = replace(blank, status="incomplete")
    observer = blank.observer
    tag = _TAG + _key(scope, observer)
    rows = await brain.store.find_memory_entries(scope, [_ROLE + "decision"], limit=_LIMIT + 1)
    replies = await brain.store.find_memory_entries(scope, [tag], limit=2 * len(VALUES) + 1)
    if max(len(rows), len(history)) > _LIMIT or len(replies) > 2 * len(VALUES):
        return missing
    rows = [r for r in rows if r["source"]["observer_id"] == observer]
    receipts = {d.delivery_id: d for d in history}
    if len(receipts) != len(history) or any(d.observer_id != observer for d in history):
        return bad
    if len(rows) != len(history) or {r["source"]["delivery_id"] for r in rows} != set(receipts):
        return missing
    timeline = sorted((row["source"] for row in rows + replies), key=lambda s: s["revision"])
    if (any(not _before(a, b) for a, b in zip(timeline, timeline[1:], strict=False))
            or any(datetime.fromisoformat(s["occurred_at"]) > now for s in timeline)):
        return bad
    acts: list[_Act] = []
    skipped = []
    seen = set()
    for row in sorted(rows, key=lambda r: r["source"]["revision"]):
        source = row["source"]
        d = receipts[source["delivery_id"]]
        review = await review_decision(brain, scope, d)
        if review.status == "unexecuted":
            skipped.append(source["source_id"])
            continue
        scene = (d.partner_id, d.context_id, d.scene_id)
        if review.status != "ok" or review.sources[0] != source["source_id"] or scene in seen:
            return bad
        seen.add(scene)
        execution = await brain.store.get_memory_entry(scope, review.sources[1])
        last = await brain.store.get_memory_entry(scope, review.sources[-1])
        if not execution or not last:
            return bad
        when = datetime.fromisoformat(execution["source"]["occurred_at"]).astimezone(UTC)
        completed = datetime.fromisoformat(last["source"]["occurred_at"])
        if completed > now:
            return bad
        acts.append(_Act(d, when, completed, last["source"]["revision"], review.observed, review.sources))
    responses: dict[str, tuple[Response, ...]] = {value: () for value in VALUES}
    for row in sorted(replies, key=lambda r: r["source"]["revision"]):
        s = row["source"]
        codes = _values(row, _MODE)
        if not _eligible(row, observer) or _values(row, _TAG) != {tag.removeprefix(_TAG)} or len(codes) != 1:
            return bad
        value, _, mode = codes.pop().partition(".")
        if value not in VALUES:
            return bad
        at = datetime.fromisoformat(s["occurred_at"])
        prior = [act for act in acts if act.last_revision < s["revision"]]
        if any(act.completed > at for act in prior):
            return bad
        item = replace(_window(prior, value, at), responses=responses[value])
        if mode == "withdraw":
            if not item.responses or item.responses[-1].mode != "keep":
                return bad
        elif mode not in ("keep", "decline") or not item.question:
            return bad
        seal = _seal(scope, observer, s["revision"] - 1, s["delivery_id"], mode, item)
        if _values(row, _SEAL) != {seal}:
            return bad
        responses[value] += (Response(mode, s["source_id"], item.days),)
    return replace(blank, tendencies=tuple(replace(_window(acts, v, now), responses=responses[v]) for v in VALUES),
                   unexecuted=tuple(skipped))


async def discover_tendencies(
    brain: BrainEngine, scope_id: str, *, observer_id: str, history: tuple[Decision, ...],
) -> Portrait:
    """Review all four values across one observer's entire scoped decision journal."""
    _validate_ids(observer=observer_id)
    if not scope_id.strip():
        raise ValueError("expected a scope")
    key = _key(scope_id, "tendencies")
    if not (await brain.profile_for(scope_id)).memory_routing:
        return Portrait("disabled", key, observer_id, 0, 0)
    revision = int((await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0))
    turn = int((await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0))
    blank = Portrait("ok", key, observer_id, revision, turn)
    result = await _read(brain, scope_id, blank, history, brain.clock.now_utc())
    if (not (await brain.profile_for(scope_id)).memory_routing
            or revision != (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0)
            or turn != (await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0)):
        return replace(blank, status="stale")
    return result
