"""Offline decisions about telling a story. No note text, persistence or transport."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .disclosure import Observation

Answer = Literal["yes", "no", "later"]
Selection = Literal["selected", "nobody", "later"]
Outcome = Literal["unknown", "private", "deferred", "pending", "selected", "withdrawn", "audience_deferred"]


def _ref(value: str) -> None:
    if type(value) is not str or not 0 < len(value) <= 128 or any(c.isspace() for c in value):
        raise ValueError("expected an opaque identifier")


@dataclass(frozen=True, slots=True)
class Intent:
    scope: str
    event_id: str
    express: Answer | None
    share: Answer | None

    def __post_init__(self) -> None:
        _ref(self.scope)
        _ref(self.event_id)
        if any(x not in ("yes", "no", "later", None) for x in (self.express, self.share)):
            raise ValueError("invalid first decision")

    @property
    def for_self(self) -> bool | None:
        """Explicit interest in a private note plus a present decision not to tell."""
        if self.express in (None, "later") or self.share in (None, "later"):
            return None
        return self.express == "yes" and self.share == "no"

    def resolve(self, ask: Callable[[], Audience | None]) -> Resolution:
        """Do not even retrieve candidate names until there is explicit interest."""
        return Resolution(self, ask() if self.share == "yes" else None)


@dataclass(frozen=True, slots=True)
class Audience:
    scope: str
    event_id: str
    offered: tuple[str, ...]
    selection: Selection
    chosen: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _ref(self.scope)
        _ref(self.event_id)
        for refs in (self.offered, self.chosen):
            if not isinstance(refs, tuple):
                raise ValueError("expected immutable recipient IDs")
            for recipient in refs:
                _ref(recipient)
            if len(set(refs)) != len(refs):
                raise ValueError("duplicate recipient")
        if not self.offered or not set(self.chosen).issubset(self.offered):
            raise ValueError("expected a choice from available recipients")
        if self.selection not in ("selected", "nobody", "later") or bool(self.chosen) != (self.selection == "selected"):
            raise ValueError("inconsistent audience choice")


@dataclass(frozen=True, slots=True)
class Resolution:
    intent: Intent
    audience: Audience | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.intent, Intent):
            raise ValueError("expected an initial decision")
        step = self.audience
        if step is not None and (
            not isinstance(step, Audience) or self.intent.share != "yes"
            or (step.scope, step.event_id) != (self.intent.scope, self.intent.event_id)
        ):
            raise ValueError("recipient choice requires a matching affirmative decision")

    @property
    def outcome(self) -> Outcome:
        if self.intent.share is None:
            return "unknown"
        if self.intent.share == "later":
            return "deferred"
        if self.intent.share == "no":
            return "private"
        if self.audience is None:
            return "pending"
        if self.audience.selection == "nobody":
            return "withdrawn"
        if self.audience.selection == "later":
            return "audience_deferred"
        return "selected"

    def observations(self) -> tuple[tuple[str, Observation], ...]:
        """Explicit choices to tell only. Never infer rejection of an unselected person."""
        if self.audience is None:
            return ()
        return tuple(
            (recipient, Observation(self.intent.scope, self.intent.event_id, "private",
                                    opportunity=True, choice="share"))
            for recipient in self.audience.chosen
        )
