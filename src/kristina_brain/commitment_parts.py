"""Bind independently revisable clauses to one delivered statement for stage 21."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .authoring import Row, _values
from .expectations import _validate_ids
from .future_self import Proposal
from .ideals import expression
from .promises import Event, Record, Term, replay_events
from .reading_change import _eligible, _key
from .state_store import SnapshotStore

if TYPE_CHECKING:
    from .engine import BrainEngine

_SEAL = "parts1."


@dataclass(frozen=True, slots=True)
class Clause:
    """A host-annotated quote. A mention preserves wording without inferring a duty."""

    key: str
    quote: str
    kind: Literal["limit", "mention", "promise", "conditional"]
    term: Term | None = None

    def __post_init__(self) -> None:
        _validate_ids(clause=self.key)
        if not self.quote.strip() or self.kind not in {"limit", "mention", "promise", "conditional"}:
            raise ValueError("expected a quoted clause and its reading")
        if self.kind != "mention" and expression(self.quote) != self.kind:
            raise ValueError("unsupported wording for this reading")
        if self.kind in {"limit", "mention"}:
            if self.term is not None:
                raise ValueError("a refusal or mention cannot create a duty")
        elif not isinstance(self.term, Term) or bool(self.term.when) != (self.kind == "conditional"):
            raise ValueError("a conditional clause requires its original condition")
        elif self.kind == "promise":
            # Apply the same wording gate as stage 20, including hidden conditions.
            Proposal(self.key, self.quote, (), self.term)


@dataclass(frozen=True, slots=True)
class Statement:
    """One host receipt. Clause keys refer to parts of this source, never extra turns."""

    delivery: str
    partner: str
    text: str
    clauses: tuple[Clause, ...]

    @property
    def source(self) -> str:
        return "reply." + self.delivery

    def __post_init__(self) -> None:
        _validate_ids(delivery=self.delivery, partner=self.partner, source=self.source)
        if not isinstance(self.clauses, tuple) or not 1 <= len(self.clauses) <= 16:
            raise ValueError("expected 1–16 clauses")
        if len({item.key for item in self.clauses}) != len(self.clauses):
            raise ValueError("duplicate clause key")
        end = 0
        for item in self.clauses:
            start = self.text.find(item.quote)
            if start < end or self.text.count(item.quote) != 1:
                raise ValueError("quotes must occur once in source order, without overlap")
            end = start + len(item.quote)
            _validate_ids(origin=f"{self.source}:{item.key}")

    def cue(self, scope: str, observer: str, turn: int) -> str:
        _validate_ids(observer=observer)
        if self.partner == observer or type(turn) is not int or turn < 0:
            raise ValueError("invalid recipient or dialogue turn")
        payload = json.dumps([observer, turn, asdict(self)], sort_keys=True, ensure_ascii=False)
        return _SEAL + _key(scope, payload)

    async def replay(
        self, brain: BrainEngine, scope: str, observer: str, events: tuple[Event, ...] = (),
    ) -> tuple[str, dict[str, Record]]:
        """Read one multi-clause receipt and a complete observer event stream in one snapshot."""
        if not isinstance(brain.store, SnapshotStore):
            raise RuntimeError("clause replay requires a read snapshot")
        async with brain.store.read_snapshot():
            rows = await brain.store.find_memory_entries(scope, (), source_ids=(self.source,), limit=1)
            row = rows[0] if rows else None
            if not row or not _eligible(row, observer) or not (await brain.profile_for(scope)).memory_routing:
                return "unverified", {}
            src = row["source"]
            reset = (await brain.store.get_expectation_state(scope) or {}).get("scene_cleared_at", 0)
            if (src["delivery_id"] != self.delivery or src["event_id"] != self.source
                    or src["revision"] <= reset or datetime.fromisoformat(src["occurred_at"]) > brain.clock.now_utc()):
                return "unverified", {}
            cue = self.cue(scope, observer, src["revision"] - 1)
            if _values(row, _SEAL) != {cue.removeprefix(_SEAL)}:
                return "unverified", {}
            initial: dict[str, tuple[Record, str, Row]] = {}
            for item in self.clauses:
                if item.term is None:
                    continue
                origin = f"{self.source}:{item.key}"
                record = Record(origin, item.term, origin, item.term, _key(scope, cue + ":" + item.key))
                initial[origin] = (record, self.partner, src)
            status, states = await replay_events(brain, scope, observer, initial, events)
            if status != "ok":
                return status, {}
            return status, {item.key: states[f"{self.source}:{item.key}"] for item in self.clauses if item.term}
