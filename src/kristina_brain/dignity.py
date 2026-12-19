"""One act, three distinct voices of evidence. No inferred value of a person."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING

from .authoring import _before, _values
from .clarification import _observed
from .expectations import _validate_ids
from .future_self import Pledge, Question
from .promises import Event
from .reading_change import _eligible, _key
from .reflection import Decision, review_decision
from .self_forgiveness import Statement, preview_position

if TYPE_CHECKING:
    from .engine import BrainEngine

_INDEX, _LINK = "dg1.act.", "dg1.line."
_LIMIT = 32
_OTHER = {
    "Я одобряю твой поступок.": "approve",
    "Я не одобряю твой поступок.": "disapprove",
    "Я в тебе разочарован.": "disappointed",
    "Я в тебе разочарована.": "disappointed",
    "Ты плохой человек.": "label",
}
_ACT = {
    "Я считаю свой поступок ошибкой.": "mistake",
    "Я считаю, что поступила правильно.": "stand",
    "Я пока не знаю, правильно ли я поступила.": "unsure",
}
_SELF = {
    "Я сохраняю уважение к себе.": "intact",
    "Мне сейчас трудно уважать себя.": "shaken",
    "Я пока не понимаю, как отношусь к себе.": "unclear",
}


@dataclass(frozen=True, slots=True)
class Breach:
    """Frozen host receipts for the optional stage 22 route."""

    question: Question
    origin: str
    writings: tuple[tuple[str, str], ...]
    pledges: tuple[tuple[str, Pledge], ...]
    events: tuple[Event, ...]
    statements: tuple[Statement, ...] = ()
    decisions: tuple[Decision, ...] = ()


@dataclass(frozen=True, slots=True)
class Line:
    source: str
    text: str

    @property
    def own(self) -> bool:
        return self.text in _ACT or self.text in _SELF


@dataclass(frozen=True, slots=True)
class Dignity:
    status: str
    observer: str
    partner: str
    anchor: str = ""
    binding: str = ""
    turn: int = 0
    revision: int = 0
    chain: str = ""
    feedback: str | None = None
    judgment: str | None = None
    respect: str | None = None
    history: tuple[Line, ...] = ()

    @property
    def disagreement(self) -> bool | None:
        """Compare explicit judgments of the same act only, never a person's worth."""
        if self.feedback not in ("approve", "disapprove") or self.judgment not in ("stand", "mistake"):
            return None
        return (self.feedback == "approve") != (self.judgment == "stand")

    def _next(self, scope: str, turn: int, line: Line) -> Dignity | None:
        _validate_ids(source=line.source)
        if (self.status != "ok" or len(self.history) >= _LIMIT or line.source == self.anchor
                or any(old.source == line.source for old in self.history)):
            return None
        if line.own:
            if not line.source.startswith("reply."):
                return None
            _validate_ids(delivery_id=line.source.removeprefix("reply."))
        elif line.text not in _OTHER:
            return None
        payload = [self.binding, self.chain, turn, asdict(line)]
        chain = _key(scope, json.dumps(payload, sort_keys=True, ensure_ascii=False))
        updated = replace(self, chain=chain, history=(*self.history, line))
        if line.text in _OTHER:
            return replace(updated, feedback=_OTHER[line.text])
        if line.text in _ACT:
            return replace(updated, judgment=_ACT[line.text])
        return replace(updated, respect=_SELF[line.text])

    def cues(self, scope_id: str, *, author_id: str, line: Line) -> list[str]:
        if author_id != (self.observer if line.own else self.partner):
            return []
        if self.binding != _binding(scope_id, self.observer, self.partner, self.anchor):
            return []
        updated = self._next(scope_id, self.turn, line)
        return [_INDEX + self.binding, _LINK + updated.chain] if updated else []

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, case: Decision | Breach, lines: tuple[Line, ...],
    ) -> bool:
        return self.status == "ok" and self == await preview_dignity(
            brain, scope_id, observer_id=self.observer, partner_id=self.partner, case=case, lines=lines,
        )


def _binding(scope: str, observer: str, partner: str, anchor: str) -> str:
    return _key(scope, json.dumps([observer, partner, anchor]))


async def _anchor(
    brain: BrainEngine, scope: str, observer: str, partner: str, case: Decision | Breach,
) -> tuple[str, str]:
    if isinstance(case, Decision):
        if (case.observer_id, case.partner_id) != (observer, partner):
            return "unverified", ""
        review = await review_decision(brain, scope, case)
        if review.status != "ok":
            return review.status, ""
        # Use the confirmed execution, not a draft or a later appraisal.
        last = await brain.store.get_memory_entry(scope, review.sources[-1])
        if not last or datetime.fromisoformat(last["source"]["occurred_at"]) > brain.clock.now_utc():
            return "unverified", ""
        return "ok", review.sources[1]
    if (partner != case.question.partner or len(dict(case.writings)) != len(case.writings)
            or len(dict(case.pledges)) != len(case.pledges)):
        return "unverified", ""
    position = await preview_position(
        brain, scope, observer_id=observer, question=case.question, decisions=case.decisions,
        writings=dict(case.writings), pledges=dict(case.pledges), events=case.events,
        origin=case.origin, statements=case.statements,
    )
    return position.status, position.breach


async def _read(
    brain: BrainEngine, scope: str, start: Dignity, lines: tuple[Line, ...],
) -> Dignity:
    invalid = Dignity("unverified", start.observer, start.partner)
    anchor = await brain.store.get_memory_entry(scope, start.anchor)
    if not anchor:
        return invalid
    previous = anchor["source"]
    rows = await brain.store.find_memory_entries(scope, [_INDEX + start.binding], limit=_LIMIT + 1)
    if len(rows) > _LIMIT or len(rows) != len(lines):
        return replace(invalid, status="incomplete")
    now = brain.clock.now_utc()
    state = start
    for row, line in zip(sorted(rows, key=lambda r: r["source"]["revision"]), lines, strict=True):
        src = row["source"]
        if (src["source_id"] != line.source or src["event_id"] != line.source
                or not _before(previous, src) or datetime.fromisoformat(src["occurred_at"]) > now
                or _values(row, _INDEX) != {state.binding}
                or any(c.startswith(("rf1.", "id1.", "fs1.", "pr1.", "sf1.")) for c in row["cues"])):
            return invalid
        if line.own:
            if not _eligible(row, state.observer) or line.source != "reply." + src["delivery_id"]:
                return invalid
        elif src["kind"] != "confirmed" or not _observed(row, state.observer, state.partner):
            return invalid
        updated = state._next(scope, src["revision"] - 1, line)
        if not updated or _values(row, _LINK) != {updated.chain}:
            return invalid
        previous, state = src, updated
    return state


async def preview_dignity(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str,
    case: Decision | Breach, lines: tuple[Line, ...],
) -> Dignity:
    """Read one attributable conversation. Never generate a reply, duty or preference."""
    _validate_ids(observer=observer_id, partner=partner_id)
    if observer_id == partner_id:
        raise ValueError("expected two distinct participants")
    blank = Dignity("unverified", observer_id, partner_id)
    if not (await brain.profile_for(scope_id)).memory_routing:
        return replace(blank, status="disabled")
    revision = (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0)
    turn = (await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0)
    status, anchor = await _anchor(brain, scope_id, observer_id, partner_id, case)
    if status != "ok":
        return replace(blank, status=status)
    binding = _binding(scope_id, observer_id, partner_id, anchor)
    start = Dignity("ok", observer_id, partner_id, anchor, binding, turn, revision)
    result = await _read(brain, scope_id, start, lines)
    if (not (await brain.profile_for(scope_id)).memory_routing
            or revision != (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0)
            or turn != (await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0)):
        return replace(blank, status="stale")
    return result
