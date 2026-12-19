"""Discover possible combinations of values. Only delivered first-person words define an ideal."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime
from itertools import combinations
from typing import TYPE_CHECKING, Literal

from .authoring import _before, _values
from .authoring_ru import _clean
from .expectations import _validate_ids
from .reading_change import _eligible, _key
from .reflection import _DECODE, _RESULT, Decision, Effects, review_decision
from .tendencies import discover_tendencies
from .value_conflicts import VALUES

if TYPE_CHECKING:
    from .engine import BrainEngine

Signal = Literal["achieved", "pending", "possibility", "local", "insufficient"]
Kind = Literal["adopt", "revise", "boundary", "clear_boundary", "accept", "decline",
               "withdraw", "reopen", "promise", "limit", "conditional"]
_TAG, _KIND, _SEAL = "id1.o.", "id1.k.", "id1.s."
_LIMIT = 32
_ACTIONS = ("сохранять свободу выбора", "говорить правду", "проявлять заботу", "сохранять близость")
_CONTROL: dict[str, Kind] = {
    "я принимаю себя такой, какая я есть": "accept",
    "я не хочу иметь идеал": "decline",
    "я отказываюсь от своего идеала": "withdraw",
    "я снова хочу подумать о своем идеале": "reopen",
    "я снимаю эту границу": "clear_boundary",
}
_PREFIX: tuple[tuple[str, Kind], ...] = (
    ("теперь мой идеал — ", "revise"), ("мой идеал — ", "adopt"),
    ("я хочу стать ", "adopt"), ("я не хочу стать ", "boundary"),
    ("я не хочу быть ", "boundary"), ("я тебе не обещаю ", "limit"),
    ("я не обещаю ", "limit"), ("я обещаю ", "promise"),
)


def expression(text: str) -> Kind | None:
    """Single standalone statement. Preserve the original wording, including any conditions."""
    if not isinstance(text, str) or len(text) > 512 or "\n" in text:
        return None
    line = _clean(text).removesuffix(".")
    if line in _CONTROL:
        return _CONTROL[line]
    # A future-tense sentence alone is ambiguous. Keep the explicit promise and its clause together.
    if re.fullmatch(r"(?:но )?вот что я (?:тебе )?обещаю(?:, и это не красивые слова)?[.:] я [а-я][а-я ,—-]*[а-я]", line):
        return "promise"
    for prefix, kind in _PREFIX:
        if not line.startswith(prefix):
            continue
        body = line[len(prefix):]
        if (not re.fullmatch(r"[а-я][а-я ,—-]*[а-я]", body)
                or re.search(r"\b(бы|якобы|наверное|возможно|цитата|говорят|кажется|сказал|сказала|повторила|прочитала|написал|написала)\b", body)
                or (kind in ("adopt", "revise") and re.search(r"\b(если|ли|или)\b", body))):
            return None
        return kind
    # Preserve a stated condition verbatim. Do not turn it into an unconditional promise.
    if re.fullmatch(r"(?:я [а-я -]+, если [а-я ,—-]+|(?:и )?если [а-я ,—-]+(?:,| —) (?:то )?я [а-я -]+)", line):
        return "conditional"
    return None


@dataclass(frozen=True, slots=True)
class Experience:
    day: date
    context: str
    observed: Effects
    plans: tuple[Effects, ...]
    sources: tuple[str, ...]
    revision: int
    completed: datetime


@dataclass(frozen=True, slots=True)
class Direction:
    pair: tuple[str, str]
    signal: Signal
    evidence: tuple[tuple[str, ...], ...]
    question: str | None = None
    draft: str | None = None


def compare(events: tuple[Experience, ...], i: int, j: int) -> Direction:
    """A real gain on each side can motivate a new combination, even before any joint success."""
    a: list[Experience] = []
    b: list[Experience] = []
    pending: list[Experience] = []
    joint: list[Experience] = []
    for e in events:
        actual = (e.observed[i], e.observed[j])
        if None in e.observed:
            pending.append(e)
        elif actual == (1, 1) and -1 not in e.observed:
            joint.append(e)
        elif actual in ((1, -1), (-1, 1)):
            forecasts = {(p[i], p[j]) for p in e.plans}
            if (actual != (e.plans[0][i], e.plans[0][j])
                    or not {(1, -1), (-1, 1)} <= forecasts or (1, 1) in forecasts):
                continue
            if any(None in p for p in e.plans):
                pending.append(e)
            elif e.observed.count(-1) == 1:
                (a if actual == (1, -1) else b).append(e)
    pair = (VALUES[i], VALUES[j])
    if joint:
        return Direction(pair, "achieved", tuple(e.sources for e in joint))
    if pending:
        return Direction(pair, "pending", tuple(e.sources for e in pending))
    for left in reversed(a):
        for right in reversed(b):
            if left.context != right.context and left.day != right.day:
                return Direction(pair, "possibility", (left.sources, right.sources),
                                 f"Хочу ли я научиться {_ACTIONS[i]} и одновременно {_ACTIONS[j]}?",
                                 f"{_ACTIONS[i].capitalize()} и одновременно {_ACTIONS[j]}.")
    return Direction(pair, "local" if a and b else "insufficient", tuple(e.sources for e in a + b))


@dataclass(frozen=True, slots=True)
class Entry:
    kind: Kind
    source: str
    text: str
    # Context of the reply, not an inference that the author adopted any of these suggestions.
    suggestions: tuple[Direction, ...] = ()


@dataclass(frozen=True, slots=True)
class IdealView:
    status: str
    binding: str
    revision: int
    turn: int
    directions: tuple[Direction, ...] = ()
    history: tuple[Entry, ...] = ()
    active: Entry | None = None
    boundary: Entry | None = None
    pause: Kind | None = None
    chain: str = ""

    @property
    def suggestions(self) -> tuple[Direction, ...]:
        if self.status != "ok" or self.active or self.pause:
            return ()
        return tuple(x for x in self.directions if x.signal == "possibility")

    def _allows(self, kind: Kind) -> bool:
        if kind == "adopt":
            return self.active is None
        if kind in ("revise", "withdraw"):
            return self.active is not None
        if kind == "clear_boundary":
            return self.boundary is not None
        if kind == "reopen":
            return self.pause is not None and self.active is None
        return True

    def _seal(self, scope: str, turn: int, delivery: str, kind: Kind, text: str) -> str:
        data = [self.binding, self.chain, turn, delivery, kind, text, [asdict(d) for d in self.suggestions]]
        return _key(scope, json.dumps(data, sort_keys=True, ensure_ascii=False))

    def delivery_cues(self, scope_id: str, *, observer_id: str, delivery_id: str, text: str) -> list[str]:
        """Use only with the actual delivered reply. No raw words enter the cue index."""
        _validate_ids(delivery_id=delivery_id, observer_id=observer_id)
        kind = expression(text)
        if (self.status != "ok" or self.binding != _key(scope_id, observer_id)
                or not kind or not self._allows(kind)):
            return []
        return [_TAG + self.binding, _KIND + kind, _SEAL + self._seal(scope_id, self.turn, delivery_id, kind, text)]

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str,
        decisions: tuple[Decision, ...], writings: Mapping[str, str],
    ) -> bool:
        return self.status == "ok" and self == await preview_ideal(
            brain, scope_id, observer_id=observer_id, decisions=decisions, writings=writings,
        )


def _apply(view: IdealView, record: Entry, seal: str) -> IdealView:
    view = replace(view, history=(*view.history, record), chain=seal)
    if record.kind in ("adopt", "revise"):
        return replace(view, active=record, pause=None)
    if record.kind in ("withdraw", "decline"):
        return replace(view, active=None, pause=record.kind)
    if record.kind in ("boundary", "clear_boundary"):
        return replace(view, boundary=record if record.kind == "boundary" else None)
    if record.kind == "accept":
        return replace(view, pause="accept" if not view.active else view.pause)
    if record.kind == "reopen":
        return replace(view, pause=None)
    return view


def _directions(events: tuple[Experience, ...]) -> tuple[Direction, ...]:
    return tuple(compare(events, i, j) for i, j in combinations(range(len(VALUES)), 2))


async def _read(
    brain: BrainEngine, scope: str, observer: str, blank: IdealView, decisions: tuple[Decision, ...],
    writings: Mapping[str, str], now: datetime,
) -> IdealView:
    invalid = replace(blank, status="unverified")
    records = await brain.store.find_memory_entries(scope, [_TAG + blank.binding], limit=_LIMIT + 1)
    if (len(records) > _LIMIT or len(records) != len(writings)
            or {r["source"]["delivery_id"] for r in records} != set(writings)):
        return replace(blank, status="incomplete")
    events = []
    for d in sorted(decisions, key=lambda d: d.turn):
        review = await review_decision(brain, scope, d)
        if review.status == "unexecuted":
            continue
        if review.status != "ok":
            return invalid
        evidence = await brain.store.find_memory_entries(
            scope, (), source_ids=review.sources[1:], limit=len(review.sources) - 1,
        )
        indexed = {r["source"]["source_id"]: r for r in evidence}
        if set(indexed) != set(review.sources[1:]):
            return invalid
        execution, last = indexed[review.sources[1]], indexed[review.sources[-1]]
        when = datetime.fromisoformat(execution["source"]["occurred_at"]).astimezone(UTC)
        end = datetime.fromisoformat(last["source"]["occurred_at"])
        if end > now:
            return invalid
        plans = (d.forecast, *(p for _, p in d.alternatives))
        # Replay what was actually known at the time of each reply. Later outcomes
        # may resolve an earlier pending result, but cannot rewrite an old question.
        versions = []
        actual: list[int | None] = [None] * len(VALUES)
        for k, source_id in enumerate(review.sources[1:], 1):
            row = indexed[source_id]
            if k > 1:
                codes = _values(row, _RESULT)
                if len(codes) != 1:
                    return invalid
                code = codes.pop()
                if len(code) != len(VALUES) or any(c not in _DECODE for c in code):
                    return invalid
                for index, c in enumerate(code):
                    if _DECODE[c] is not None:
                        actual[index] = _DECODE[c]
            s = row["source"]
            versions.append(Experience(when.date(), d.context_id, tuple(actual), plans, review.sources[:k+1],
                                       s["revision"], datetime.fromisoformat(s["occurred_at"])))
        if versions[-1].observed != review.observed:
            return invalid
        events.append(versions)
    view = blank
    previous = None
    for row in sorted(records, key=lambda r: r["source"]["revision"]):
        s = row["source"]
        at = datetime.fromisoformat(s["occurred_at"])
        if (not _eligible(row, observer) or _values(row, _TAG) != {blank.binding} or at > now
                or (previous and not _before(previous, s))):
            return invalid
        prior = tuple(snapshot[-1] for versions in events
                      if (snapshot := [e for e in versions if e.revision < s["revision"]]))
        if any(e.completed > at for e in prior):
            return invalid
        view = replace(view, directions=_directions(prior))
        delivery = s["delivery_id"]
        text = writings[delivery]
        kind = expression(text)
        if not kind or not view._allows(kind) or _values(row, _KIND) != {kind}:
            return invalid
        seal = view._seal(scope, s["revision"] - 1, delivery, kind, text)
        if _values(row, _SEAL) != {seal}:
            return invalid
        view = _apply(view, Entry(kind, s["source_id"], text, view.suggestions), seal)
        previous = s
    current = _directions(tuple(versions[-1] for versions in events))
    if view.active or view.pause:
        current = tuple(replace(d, question=None, draft=None) for d in current)
    return replace(view, directions=current)


async def preview_ideal(
    brain: BrainEngine, scope_id: str, *, observer_id: str,
    decisions: tuple[Decision, ...], writings: Mapping[str, str],
) -> IdealView:
    """One observer and scope. Reuse the stage 18 complete-history and receipt checks."""
    snapshot = dict(writings)
    portrait = await discover_tendencies(brain, scope_id, observer_id=observer_id, history=decisions)
    blank = IdealView(portrait.status, _key(scope_id, observer_id), portrait.revision, portrait.turn)
    if portrait.status != "ok":
        return blank
    view = await _read(brain, scope_id, observer_id, blank, decisions, snapshot, brain.clock.now_utc())
    if (snapshot != writings or not (await brain.profile_for(scope_id)).memory_routing
            or portrait.revision != (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0)
            or portrait.turn != (await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0)):
        return replace(blank, status="stale")
    return view
