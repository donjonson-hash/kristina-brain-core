"""Optional, revisable words about one past act. Never a score or a duty to forgive."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING

from .authoring import _before, _values
from .dialogue import dialogue_proactive_block_reason
from .expectations import _validate_ids
from .future_self import Pledge, Question, View, preview_future
from .promises import Event
from .reading_change import _eligible, _key
from .reflection import Decision

if TYPE_CHECKING:
    from .engine import BrainEngine

_INDEX, _LINK = "sf1.act.", "sf1.link."
_LIMIT = 32
_WORDS = {
    "Я сожалею об этом поступке.": ("regret", "expressed"),
    "Я больше не сожалею об этом поступке.": ("regret", "withdrawn"),
    "Я принимаю эту часть своего прошлого.": ("acceptance", "accepted"),
    "Я пока не готова принять эту часть своего прошлого.": ("acceptance", "not_ready"),
    "Я пока не готова себя простить.": ("forgiveness", "not_ready"),
    "Я прощаю себя за этот поступок.": ("forgiveness", "forgiven"),
    "Я снова не знаю, простила ли я себя.": ("forgiveness", "uncertain"),
    "Я не хочу сейчас об этом говорить.": ("conversation", "paused"),
    "Я хочу вернуться к этому разговору.": ("conversation", "reopened"),
}


@dataclass(frozen=True, slots=True)
class Statement:
    delivery_id: str
    text: str


@dataclass(frozen=True, slots=True)
class Position:
    status: str
    origin: str
    breach: str = ""
    binding: str = ""
    chain: str = ""
    turn: int = 0
    regret: str | None = None
    acceptance: str | None = None
    forgiveness: str | None = None
    conversation: str | None = None
    history: tuple[Statement, ...] = ()
    return_status: str = "unavailable"

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, question: Question,
        decisions: tuple[Decision, ...], writings: Mapping[str, str], pledges: Mapping[str, Pledge],
        events: tuple[Event, ...], origin: str, statements: tuple[Statement, ...],
    ) -> bool:
        return self.status == "ok" and self == await preview_position(
            brain, scope_id, observer_id=observer_id, question=question, decisions=decisions,
            writings=writings, pledges=pledges, events=events, origin=origin, statements=statements,
        )

    def _next(self, scope: str, turn: int, words: Statement) -> Position | None:
        _validate_ids(delivery_id=words.delivery_id, source_id="reply." + words.delivery_id)
        if (self.status != "ok" or words.text not in _WORDS or len(self.history) >= _LIMIT
                or any(p.delivery_id == words.delivery_id for p in self.history)):
            return None
        axis, value = _WORDS[words.text]
        payload = [self.binding, self.chain, turn, asdict(words)]
        link = _key(scope, json.dumps(payload, sort_keys=True, ensure_ascii=False))
        updated = replace(self, chain=link, history=(*self.history, words))
        if axis == "regret":
            return replace(updated, regret=value)
        if axis == "acceptance":
            return replace(updated, acceptance=value)
        if axis == "forgiveness":
            return replace(updated, forgiveness=value)
        return replace(updated, conversation=value)

    def delivery_cues(self, scope_id: str, observer_id: str, words: Statement) -> list[str]:
        if self.binding != _binding(scope_id, observer_id, self.origin, self.breach):
            return []
        updated = self._next(scope_id, self.turn, words)
        return [_INDEX + self.binding, _LINK + updated.chain] if updated else []


def _binding(scope: str, observer: str, origin: str, breach: str) -> str:
    return _key(scope, json.dumps([observer, origin, breach]))


async def preview_position(
    brain: BrainEngine, scope_id: str, *, observer_id: str, question: Question,
    decisions: tuple[Decision, ...], writings: Mapping[str, str], pledges: Mapping[str, Pledge],
    events: tuple[Event, ...], origin: str, statements: tuple[Statement, ...],
) -> Position:
    """Verify stage 21 and this act's independent journal, without changing either."""
    _validate_ids(origin=origin)
    words, receipts = dict(writings), dict(pledges)
    view = await preview_future(brain, scope_id, observer_id=observer_id, question=question,
                                decisions=decisions, writings=words, pledges=receipts, events=events)
    if view.status != "ok":
        return Position(view.status, origin)
    # All supported statements are standalone. A single receipt cannot also
    # attest to a different pledge, negotiation event or recorded decision.
    reserved = set(words) | {e.source.removeprefix("reply.") for e in events if e.own}
    reserved.update(d.delivery_id for d in decisions)
    if any(line.delivery_id in reserved for line in statements):
        return Position("unverified", origin)
    result = await _replay(brain, scope_id, view, origin, statements)
    routing = (await brain.profile_for(scope_id)).memory_routing
    revision = (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0)
    dialogue = await brain.store.get_dialogue_state(scope_id) or {}
    if (not routing or view.portrait.revision != revision or view.portrait.turn != dialogue.get("revision", 0)
            or words != writings or receipts != pledges):
        return Position("stale", origin)
    if result.status != "ok":
        return result
    # This optional topic can only be considered after an explicit return.
    # The partner's space and the ordinary dialogue checks still apply.
    reason = result.conversation or "unrequested"
    if reason == "reopened":
        reason = dialogue_proactive_block_reason(dialogue, brain.clock.now_utc()) or "consider"
    return replace(result, return_status=reason)


async def _replay(
    brain: BrainEngine, scope: str, view: View, origin: str, statements: tuple[Statement, ...],
) -> Position:
    incident = next((r.breach for r in view.records if r.origin == origin), None)
    if not incident:
        return Position("no_breach", origin)
    binding = _binding(scope, view.observer, origin, incident)
    position = Position("ok", origin, incident, binding, turn=view.portrait.turn)
    records = await brain.store.find_memory_entries(scope, [_INDEX + binding], limit=_LIMIT + 1)
    if len(records) > _LIMIT or len(records) != len(statements):
        return Position("incomplete", origin)
    anchor = await brain.store.find_memory_entries(scope, (), source_ids=(incident,), limit=1)
    if not anchor:
        return Position("unverified", origin)
    previous = anchor[0]["source"]
    now = brain.clock.now_utc()
    for row, statement in zip(sorted(records, key=lambda r: r["source"]["revision"]), statements, strict=True):
        src = row["source"]
        if (not _eligible(row, view.observer) or not _before(previous, src)
                or datetime.fromisoformat(src["occurred_at"]) > now
                or src["delivery_id"] != statement.delivery_id
                or src["source_id"] != src["event_id"] or src["source_id"] != "reply." + statement.delivery_id
                or _values(row, _INDEX) != {binding}):
            return Position("unverified", origin)
        next_state = position._next(scope, src["revision"] - 1, statement)
        if not next_state or _values(row, _LINK) != {next_state.chain}:
            return Position("unverified", origin)
        position = next_state
        previous = src
    return position
