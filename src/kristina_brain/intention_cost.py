"""Estimate the value of revisiting a forecast. Offline, no execution or energy debits."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from statistics import fmean
from typing import Any, Literal

from ._source_read import current_source_read
from .engine import BrainEngine
from .expectations import needs_evidence_review
from .impulse import Impulse, Watch
from .private_intention import Deliberation, Operation, Reading, _accepted_watch, _Option
from .respite import RespiteView
from .routing import active_zones
from .state_store import SnapshotStore

_MIN_HISTORY = 16
_MAX_HISTORY = 24
_WARMUP = 8
_MARGIN = 0.01
Row = dict[str, Any]
Reason = Literal["no_focus", "no_history", "unavailable", "no_gain", "close", "chosen"]


@dataclass(frozen=True, slots=True)
class Prices:
    """Hypothetical effort per record or adjacent pair, fixed before the break ends."""
    review: float = 0.001
    compare: float = 0.002

    def __post_init__(self) -> None:
        for price in (self.review, self.compare):
            if type(price) not in (int, float) or not 0 < price <= 1:
                raise ValueError("expected a unit price in (0, 1]")


@dataclass(frozen=True, slots=True)
class Quote:
    operation: Operation
    loss: float
    effort: float
    net: float
    affordable: bool


@dataclass(frozen=True, slots=True)
class Assessment:
    """Current comparison. It can differ from a still-held earlier intention."""
    reason: Reason
    selected: Operation | None = None
    defer_loss: float | None = None
    capacity: float | None = None
    weight: float | None = None
    quotes: tuple[Quote, ...] = ()
    observations: int = 0


@dataclass(frozen=True, slots=True)
class _History:
    count: int
    defer: float
    review: float
    compare: float
    original: float
    frequencies: tuple[float, float]


def alternatives(past: tuple[int, ...]) -> tuple[float, float]:
    """Smoothed overall and one-step conditional frequencies in this prefix."""
    if not past or any(type(x) is not int or x not in (0, 1) for x in past):
        raise ValueError("expected a nonempty binary history")
    matched = [past[i + 1] for i in range(len(past) - 1) if past[i] == past[-1]]
    return (sum(past) + 1) / (len(past) + 2), (sum(matched) + 1) / (len(matched) + 2)


def _estimate(past: tuple[int, ...], original: float) -> _History:
    # Retrospective shadow predictions. Never score an observation on its own fit.
    rows = [(past[i], *alternatives(past[:i])) for i in range(_WARMUP, len(past))]
    return _History(len(past), fmean((original - y) ** 2 for y, _, _ in rows),
                    fmean((a - y) ** 2 for y, a, _ in rows), fmean((b - y) ** 2 for y, _, b in rows),
                    original, alternatives(past))


def _evidence(row: Row, role: str, entries: dict[str, Row], observer: str, opened: datetime) -> datetime | None:
    origin = row.get(role + "_origin") or {}
    entry = entries.get(origin.get("source_id", ""))
    if not entry or origin.get("kind") not in ("observed", "confirmed"):
        return None
    source = entry["source"]
    zones = active_zones(entry)
    at = datetime.fromisoformat(source["occurred_at"])
    if (source["observer_id"] != observer or source["channel"] != "observation"
            or source["kind"] != origin["kind"] or source["revision"] != row[role + "_revision"]
            or source["event_id"] != row[role + "_event_id"] or at > opened
            or "semantic" not in zones or "prospective" in zones):
        return None
    return at


def _history(item: Row, rows: list[Row], entries: dict[str, Row], watch: Watch, cleared: int) -> _History | None:
    current = _evidence(item, "source", entries, watch.observer_id, watch.opened)
    if current is None or len(rows) < _MIN_HISTORY or item.get("delivered_reply_id") is not None:
        return None
    previous_rev = cleared
    previous_at = None
    past = []
    for row in rows:
        start = _evidence(row, "source", entries, watch.observer_id, watch.opened)
        end = _evidence(row, "outcome", entries, watch.observer_id, watch.opened)
        if (start is None or end is None or not start <= end <= current
                or (previous_at is not None and previous_at > start)
                or not previous_rev < row["source_revision"] < row["outcome_revision"] < item["source_revision"]
                or row.get("delivered_reply_id") is not None or row["prediction"] != item["prediction"]
                or row["outcome"] not in ("occurred", "did_not_occur")):
            return None
        previous_rev, previous_at = row["outcome_revision"], end
        past.append(int(row["outcome"] == "occurred"))
    return _estimate(tuple(past), item["prediction"])


async def _load(brain: BrainEngine, watch: Watch) -> dict[tuple[str, str], _History]:
    if not isinstance(brain.store, SnapshotStore):
        raise RuntimeError("cost comparison needs a snapshot")
    async with brain.store.read_snapshot():
        if not await current_source_read(brain, watch.scope_id, watch.revision, watch.turn):
            raise ValueError("memory changed at opening")
        memory = await brain.store.get_expectation_state(watch.scope_id) or {}
        if needs_evidence_review(memory) or not memory.get("checked_outcomes"):
            return {}
        pending = memory.get("pending", [])
        history = memory.get("history", [])
        ids = sorted({origin["source_id"] for row in pending + history
                      for role in ("source_origin", "outcome_origin")
                      if (origin := row.get(role)) and origin.get("source_id")})
        entries = await brain.store.find_memory_entries(watch.scope_id, (), source_ids=ids, limit=len(ids))
        index = {entry["source"]["source_id"]: entry for entry in entries}
        result = {}
        for item in pending:
            rows = [row for row in history if row["key"] == item["key"]][-_MAX_HISTORY:]
            evidence = _history(item, rows, index, watch, memory.get("scene_cleared_at", 0))
            if evidence is not None:
                result[item["expectation_id"], item["source_origin"]["source_id"]] = evidence
        return result


class CostStudy(Deliberation):
    """Read-only comparison bound to the same minute clock and watch as the original."""
    def __init__(self, brain: BrainEngine, watch: Watch, prices: Prices,
                 histories: dict[tuple[str, str], _History]) -> None:
        super().__init__(brain, watch)
        self._prices = prices
        self._histories = histories

    def assessment(self, row: Reading) -> Assessment:
        if row is not self._last or row.status in ("closed", "stale"):
            raise ValueError("expected the current reading of this session")
        return self._assess(row.impulse)

    def forecast(self, row: Reading) -> tuple[float, float] | None:
        """Compare original and revised estimates only for the actual held step."""
        self.assessment(row)
        plan = row.intention
        if plan is None:
            return None
        history = self._histories[plan.expectation_id, plan.source_id]
        return history.original, history.frequencies[0 if plan.operation == "review_basis" else 1]

    def _assess(self, view: Impulse) -> Assessment:
        if view.status != "focused" or view.energy is None or view.pressure is None:
            return Assessment("no_focus")
        candidate = view.candidates[0]
        history = self._histories.get((candidate.expectation_id, candidate.source_id))
        if history is None:
            return Assessment("no_history")
        capacity = view.energy * max(0.0, 1 - view.pressure)
        if capacity <= 0:
            return Assessment("unavailable", defer_loss=history.defer, capacity=capacity)
        weight = candidate.strength / capacity

        def quote(operation: Operation, loss: float, effort: float) -> Quote:
            net = weight * (history.defer - loss) - effort / capacity
            return Quote(operation, loss, effort, net, effort <= capacity)

        quotes = (quote("review_basis", history.review, self._prices.review * history.count),
                  quote("compare_outcomes", history.compare, self._prices.compare * (history.count - 1)))
        choices = sorted((q for q in quotes if q.affordable), key=lambda q: -q.net)
        reason: Reason
        selected = None
        if not choices:
            reason = "unavailable"
        elif choices[0].net <= 0:
            reason = "no_gain"
        elif choices[0].net - max([0.0, *(q.net for q in choices[1:])]) <= _MARGIN:
            reason = "close"
        else:
            reason, selected = "chosen", choices[0].operation
        return Assessment(reason, selected, history.defer, capacity, weight, quotes, history.count)

    def _select(self, view: Impulse) -> _Option | None:
        operation = self._assess(view).selected
        if operation is None:
            return None
        candidate = view.candidates[0]
        return _Option(candidate.expectation_id, candidate.source_id, operation)


async def begin_cost_study(
    brain: BrainEngine, pause: RespiteView, *, observer_id: str, prices: Prices = Prices(),
) -> CostStudy:
    """No topic, preferred operation or future outcome is supplied by the caller."""
    watch = await _accepted_watch(brain, pause, observer_id)
    return CostStudy(brain, watch, prices, await _load(brain, watch))
