"""Offline observations of unsolicited contact. No access to messages or live stores."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import KW_ONLY, dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Gate:
    absolute_margin: float | None
    relative_margin: float | None
    cause: Literal["absolute", "relative", "both", "neither", "unknown"]
    conflict: bool | None


def diagnose(desires: Mapping[str, float] | None, silence_reason: str | None) -> Gate:
    """Use only the score vector evaluated by the actual silence check, including its modifiers.

    Margins are signed excesses; equality triggers wants_space. An earlier gate
    (night, user pause) or a missing observation cannot contradict these scores.
    """
    keys = ("be_alone", "talk", "share", "ask")
    if desires is None or any(desires.get(k) is None for k in keys):
        return Gate(None, None, "unknown", None)
    values = [desires[k] for k in keys]
    if any(type(x) not in (float, int) or not 0 <= x <= 1 for x in values):
        raise ValueError("expected finite desires between zero and one")
    alone, *outreach = values
    absolute, relative = alone - 0.58, alone - max(outreach)
    cause: Literal["absolute", "relative", "both", "neither"]
    if absolute >= 0:
        cause = "both" if relative >= 0 else "absolute"
    else:
        cause = "relative" if relative >= 0 else "neither"
    conflict = None
    if silence_reason in ("", "wants_space"):
        conflict = (silence_reason == "wants_space") != (cause != "neither")
    return Gate(absolute, relative, cause, conflict)


@dataclass(frozen=True, slots=True)
class Observation:
    """One check. Opportunity means the specific topic could actually be offered.

    A choice requires its own direct observation in the same check. A reply is
    independent evidence of contact in this window, not evidence about the topic.
    """

    scope: str
    window_id: str
    topic: str
    _: KW_ONLY
    silence_reason: str | None = None
    replied: bool = False
    opportunity: bool | None = None
    choice: Literal["share", "withhold"] | None = None
    delivered: bool | None = None
    error: bool = False

    def __post_init__(self) -> None:
        if any(type(k) is not str or not k or k != k.strip() for k in (self.scope, self.window_id, self.topic)):
            raise ValueError("expected a scoped window and topic")
        if (type(self.replied) is not bool or type(self.error) is not bool
                or any(v is not None and type(v) is not bool for v in (self.opportunity, self.delivered))
                or self.choice not in (None, "share", "withhold")
                or (self.silence_reason is not None and type(self.silence_reason) is not str)):
            raise ValueError("invalid observation")


Status = Literal["censored", "unknown", "error", "ambiguous", "shared", "withheld", "delivered_only", "undecided"]


@dataclass(frozen=True, slots=True)
class Window:
    scope: str
    window_id: str
    topic: str
    checks: int
    replied: bool
    delivered: bool | None
    status: Status
    errors: int
    opportunities: int


def _classify(checks: list[Observation]) -> Status:
    # Never combine availability on one attempt with a choice from a different attempt.
    for row in checks:
        if (row.silence_reason and (row.opportunity or row.delivered)
                or row.delivered and row.opportunity is False
                or row.choice and row.opportunity is not True):
            return "ambiguous"
    choices = {row.choice for row in checks if row.choice}
    if "withhold" in choices and ("share" in choices or any(row.delivered for row in checks)):
        return "ambiguous"
    # A later delivery failure does not negate a documented decision to share.
    if choices:
        return "shared" if "share" in choices else "withheld"
    if any(row.delivered for row in checks):
        return "delivered_only"
    if any(row.error for row in checks):
        return "error"
    if any(row.opportunity for row in checks):
        return "undecided"
    if all(row.silence_reason or row.opportunity is False for row in checks):
        return "censored"
    return "unknown"


def group_windows(rows: Iterable[Observation]) -> tuple[Window, ...]:
    """One outcome per recipient, opportunity window and topic, irrespective of polling rate."""
    groups: dict[tuple[str, str, str], list[Observation]] = {}
    for row in rows:
        groups.setdefault((row.scope, row.window_id, row.topic), []).append(row)
    results = []
    for key, checks in sorted(groups.items()):
        delivery = {row.delivered for row in checks}
        delivered = True if True in delivery else False if delivery == {False} else None
        results.append(Window(*key, len(checks), any(row.replied for row in checks), delivered,
                              _classify(checks), sum(row.error for row in checks),
                              sum(row.opportunity is True for row in checks)))
    return tuple(results)
