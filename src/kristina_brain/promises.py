"""Replay explicit revisions and consequences without rewriting a speaker's words."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING

from .authoring import Row, _before, _values
from .clarification import _observed
from .expectations import _validate_ids
from .reading_change import _eligible, _key

if TYPE_CHECKING:
    from .engine import BrainEngine

_INDEX, _LINK = "pr1.o.", "pr1.l."
MAX_EVENTS = 64
_OWN = {"explain", "blocked", "offer", "release", "withdraw", "acknowledge", "remedy"}
_LINES = {
    "blocked": "Я не могу выполнить это обещание.",
    "release": "Прошу освободить меня от этого обещания.",
    "withdraw": "Я отзываю своё предложение.",
    "accept": "Я принимаю это предложение.",
    "reject": "Я отклоняю это предложение.",
    "trigger": "Подтверждаю, что условие наступило.",
    "kept": "Подтверждаю, что обещание выполнено.",
    "breach": "Подтверждаю, что обещание нарушено.",
    "acknowledge": "Я нарушила обещание и принимаю ответственность за последствия.",
    "repaired": "Подтверждаю, что ущерб возмещён.",
}
_PREFIX = {"explain": "Я объясняю свой выбор тем, что ", "offer": "Предлагаю вместо этого ", "impact": "Из-за этого ", "remedy": "Чтобы исправить это, я "}


@dataclass(frozen=True, slots=True)
class Term:
    action: str
    when: str | None = None

    def __post_init__(self) -> None:
        _validate_ids(action=self.action)
        if self.when is not None:
            _validate_ids(condition=self.when)


@dataclass(frozen=True, slots=True)
class Event:
    source: str
    origin: str
    kind: str
    target: str
    text: str
    replacement: Term | None = None

    @property
    def own(self) -> bool:
        return self.kind in _OWN

    def valid(self) -> bool:
        _validate_ids(source=self.source, origin=self.origin, target=self.target)
        if self.own and (not self.source.startswith("reply.") or not self.source.removeprefix("reply.")):
            return False
        if self.kind == "offer":
            if not isinstance(self.replacement, Term) or self.replacement.when is not None:
                return False
            if re.search(r"\b(если|возможно|когда|пока|или|бы|при)\b", self.text.lower()):
                return False
        elif self.replacement is not None:
            return False
        if self.kind in _PREFIX:
            return bool(re.fullmatch(_PREFIX[self.kind] + r"[а-яё][а-яё ,—-]{1,200}[а-яё]\.", self.text))
        return self.kind in _LINES and self.text == _LINES[self.kind]


@dataclass(frozen=True, slots=True)
class Record:
    origin: str
    original: Term
    version: str
    due: Term | None
    chain: str
    status: str = "active"
    blocked: bool = False
    pending: Event | None = None
    breach: str | None = None
    impact: Event | None = None
    acknowledged: bool = False
    remedy: Event | None = None
    repaired: bool = False
    history: tuple[Event, ...] = ()

    def targets(self) -> dict[str, str]:
        """A reference must point to the exact version, request, breach or repair."""
        allowed: dict[str, str] = {}
        if self.due:
            allowed["explain"] = self.version
            if not self.blocked:
                allowed["blocked"] = self.version
            if self.pending:
                for kind in ("accept", "reject", "withdraw"):
                    allowed[kind] = self.pending.source
            else:
                allowed.update(offer=self.version, release=self.version)
            if self.due.when:
                allowed["trigger"] = self.version
            else:
                allowed.update(kept=self.version, breach=self.version)
        elif self.breach:
            if not self.impact:
                allowed["impact"] = self.breach
            if not self.acknowledged:
                allowed["acknowledge"] = self.breach
            elif not self.remedy:
                allowed["remedy"] = self.breach
            elif not self.repaired:
                allowed["repaired"] = self.remedy.source
        return allowed

    def advance(self, e: Event, link: str) -> Record | None:
        if (e.origin != self.origin or self.targets().get(e.kind) != e.target or not e.valid()
                or e.source == self.origin or any(old.source == e.source for old in self.history)):
            return None
        row = replace(self, history=(*self.history, e), chain=link)
        if e.kind == "explain":
            # Evidence of an explanation cannot establish performance or consent.
            return row
        if e.kind == "blocked":
            return replace(row, blocked=True)
        if e.kind in ("offer", "release"):
            if e.replacement == self.due:
                return None
            return replace(row, pending=e)
        if e.kind in ("reject", "withdraw"):
            return replace(row, pending=None)
        if e.kind == "accept" and self.pending:
            due = self.pending.replacement
            return replace(row, due=due, version=e.source, blocked=False, pending=None,
                           status="active" if due else "released")
        if e.kind == "trigger" and self.due:
            return replace(row, due=Term(self.due.action))
        if e.kind in ("kept", "breach"):
            broken = e.kind == "breach"
            return replace(row, status="breached" if broken else "kept", due=None,
                           blocked=False, pending=None, breach=e.source if broken else None)
        if e.kind == "impact":
            return replace(row, impact=e)
        if e.kind == "acknowledge":
            return replace(row, acknowledged=True)
        if e.kind == "remedy":
            return replace(row, remedy=e)
        if e.kind == "repaired":
            return replace(row, repaired=True)
        return None

    def link(self, scope: str, observer: str, turn: int, event: Event) -> str:
        data = [observer, self.chain, turn, asdict(event)]
        return _key(scope, json.dumps(data, sort_keys=True, ensure_ascii=False))

    def cues(self, scope: str, observer: str, turn: int, event: Event) -> list[str]:
        link = self.link(scope, observer, turn, event)
        if self.advance(event, link) is None:
            return []
        return [_INDEX + _key(scope, observer), _LINK + link]


async def replay_events(
    brain: BrainEngine, scope: str, observer: str, initial: dict[str, tuple[Record, str, Row]],
    events: tuple[Event, ...],
) -> tuple[str, dict[str, Record]]:
    """Verify the whole observer's stream before projecting the selected thread."""
    tag = _key(scope, observer)
    rows = await brain.store.find_memory_entries(scope, [_INDEX + tag], limit=MAX_EVENTS + 1)
    if len(rows) > MAX_EVENTS or len(rows) != len(events):
        return "incomplete", {}
    ordered = sorted(rows, key=lambda r: r["source"]["revision"])
    if [r["source"]["source_id"] for r in ordered] != [e.source for e in events]:
        return "unverified", {}
    states = {k: v[0] for k, v in initial.items()}
    previous = None
    seen = set(initial)
    now = brain.clock.now_utc()
    for row, event in zip(ordered, events, strict=True):
        src = row["source"]
        if event.origin not in initial or event.source in seen:
            return "unverified", {}
        _, partner, start = initial[event.origin]
        if (not _before(start, src) or (previous and not _before(previous, src))
                or datetime.fromisoformat(src["occurred_at"]) > now
                or src["event_id"] != event.source or _values(row, _INDEX) != {tag}):
            return "unverified", {}
        if event.own:
            if not _eligible(row, observer) or event.source != "reply." + src["delivery_id"]:
                return "unverified", {}
        elif src["kind"] != "confirmed" or not _observed(row, observer, partner):
            return "unverified", {}
        current = states[event.origin]
        link = current.link(scope, observer, src["revision"] - 1, event)
        if _values(row, _LINK) != {link}:
            return "unverified", {}
        updated = current.advance(event, link)
        if not updated:
            return "unverified", {}
        states[event.origin] = updated
        previous = src
        seen.add(event.source)
    return "ok", states
