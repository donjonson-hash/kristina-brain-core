"""Offline, single-decision probe. No provider, transport, or memory writes."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from operator import is_
from typing import Literal, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .affect_shadow import _key
from .cognitive_input import Fact
from .provenance import OpaqueId
from .recovery import Recovery

Feeling = Literal["warmth", "sadness"]


class _Value(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, revalidate_instances="always")


class Meaning(_Value):
    """Complete annotation in the small farewell vocabulary. No inferred defaults."""

    content: frozenset[Literal["farewell", "thanks"]]
    disclosed: frozenset[Feeling]
    commitments: frozenset[Literal["plan_route", "write_first"]]

    @model_validator(mode="after")
    def _nonempty(self) -> Self:
        if not (self.content or self.disclosed or self.commitments):
            raise ValueError("use unknown for unclassified speech")
        return self


class Intent(_Value):
    feelings: frozenset[Feeling]
    allowed: frozenset[Feeling]
    choice: Literal["speak", "pause"] | None
    selected: Meaning | None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (self.choice == "speak") != (self.selected is not None):
            raise ValueError("only a decision to speak has selected public meaning")
        if not self.allowed <= self.feelings or (self.selected and not self.selected.disclosed <= self.allowed):
            raise ValueError("disclosure must be both authorized and chosen")
        return self


class Public(_Value):
    speaker: OpaqueId
    recipient: OpaqueId
    meaning: Meaning


class Binding(_Value):
    scope: str
    event_id: OpaqueId
    source_id: OpaqueId
    source_revision: int = Field(ge=1)
    emotional_version: int = Field(ge=0)
    decision_version: int = Field(ge=1)
    speaker: OpaqueId
    recipient: OpaqueId


@dataclass(frozen=True, slots=True)
class Decision:
    """One core-owned snapshot. Never pass this object to a renderer or reviewer."""

    fact: Fact
    experience: Recovery
    version: int
    intent: Intent

    def __post_init__(self) -> None:
        view = self.experience.view
        if (self.fact.scope != view.scope or self.fact.source != view.source
                or self.fact.revision != self.experience.source_revision):
            raise ValueError("experience and input refer to different observations")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("need a positive decision version")
        object.__setattr__(self, "intent", Intent.model_validate(self.intent))

    @property
    def key(self) -> Binding:
        source = self.fact.source
        return Binding(scope=self.fact.scope, event_id=source.event_id, source_id=source.source_id,
                       source_revision=self.fact.revision, emotional_version=self.experience.view.version,
                       decision_version=self.version, speaker=source.observer_id, recipient=source.author_id)

    @property
    def public(self) -> Public | None:
        if self.intent.selected is None:
            return None
        return Public(speaker=self.key.speaker, recipient=self.key.recipient, meaning=self.intent.selected)


class Candidate(_Value):
    speaker: OpaqueId
    recipient: OpaqueId
    text: str = Field(min_length=1, pattern=r"\S")


class Assessment(_Value):
    """A separate observer binds a complete reading, or unknown, to these exact words."""

    candidate: Candidate
    reviewer: OpaqueId
    reading: Public | None


class Ticket(_Value):
    key: Binding
    attempt: UUID
    candidate: Candidate


class Receipt(_Value):
    ticket: Ticket
    receipt_id: OpaqueId
    delivered: bool


class Refusal(Enum):
    REFUSED = "refused"


Status = Literal[
    "no_decision", "pause", "refused", "unknown", "distorted", "pending", "undelivered", "delivered"
]


@dataclass(frozen=True, slots=True)
class Outcome:
    status: Status
    ticket: Ticket | None = None


class Probe:
    """One serial, in-memory run per frozen decision. Only validated attempts get tickets."""

    def __init__(self, decision: Decision) -> None:
        self._decision = decision
        self._pending: dict[UUID, Ticket] = {}
        self._receipts: dict[UUID, Receipt] = {}

    @property
    def decision(self) -> Decision:
        return self._decision

    def attempt(self, *, generator: OpaqueId, render: Callable[[Public], Candidate | Refusal],
                assess: Callable[[Candidate], Assessment | None]) -> Outcome:
        expected = self.decision.public
        if expected is None:
            return Outcome("pause" if self.decision.intent.choice == "pause" else "no_decision")

        _key(generator)
        # Separate copies keep the reference value out of both callbacks.
        output = render(expected.model_copy(deep=True))
        if output is Refusal.REFUSED:
            return Outcome("refused")
        candidate = Candidate.model_validate(output)
        if (candidate.speaker, candidate.recipient) != (expected.speaker, expected.recipient):
            return Outcome("distorted")
        if is_(render, assess):
            return Outcome("unknown")
        report = assess(candidate.model_copy(deep=True))
        if report is None:
            return Outcome("unknown")
        report = Assessment.model_validate(report)
        if report.reviewer == generator or report.candidate != candidate or report.reading is None:
            return Outcome("unknown")
        if report.reading != expected:
            return Outcome("distorted")

        ticket = Ticket(key=self.decision.key, attempt=uuid4(), candidate=candidate)
        self._pending[ticket.attempt] = ticket
        return Outcome("pending", ticket)

    def record(self, receipt: Receipt) -> Outcome:
        """Accept a trusted host's terminal transport result once. No implicit delivery."""
        receipt = Receipt.model_validate(receipt)
        ticket = receipt.ticket
        previous = self._receipts.get(ticket.attempt)
        if previous is not None:
            if previous != receipt:
                raise ValueError("contradictory transport result")
        else:
            if self._pending.get(ticket.attempt) != ticket:
                raise ValueError("receipt does not match a pending, approved candidate")
            if any(r.receipt_id == receipt.receipt_id for r in self._receipts.values()):
                raise ValueError("receipt already used for another attempt")
            del self._pending[ticket.attempt]
            self._receipts[ticket.attempt] = receipt
        return Outcome("delivered" if receipt.delivered else "undelivered", ticket)

    @property
    def said(self) -> tuple[Receipt, ...]:
        """Public evidence only. Never projects pending, failed, or unreviewed text."""
        return tuple(r for r in self._receipts.values() if r.delivered)
