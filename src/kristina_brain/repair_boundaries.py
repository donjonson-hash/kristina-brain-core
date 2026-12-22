"""Direct repair only. Recipient boundaries and private decisions never emit messages."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, TypeVar

from .affect_shadow import _key
from .repair_intention import Reflection, Timeline
from .self_inquiry import Tick
from .self_responsibility import Entry

Stance = Literal["allow", "decline", "withdraw"]
Permission = Literal["unknown", "declined", "withdrawn", "other_channel", "allowed"]
Choice = Literal["refrain", "proceed"]


@dataclass(frozen=True, slots=True)
class Parties:
    scope: str
    synthetic: bool
    sender: str
    recipient: str

    def __post_init__(self) -> None:
        for key in (self.scope, self.sender, self.recipient):
            _key(key)
        if self.sender == self.recipient or type(self.synthetic) is not bool:
            raise ValueError("need two distinct parties and a source kind")


@dataclass(frozen=True, slots=True)
class Proposal(Entry):
    """One direct intervention, with an exact content reference. Still private."""
    intention: Reflection
    channel: str
    content: str

    def __post_init__(self) -> None:
        Entry.__post_init__(self)
        _key(self.channel)
        _key(self.content)
        if self.intention.beneficiary is None or self.at <= self.intention.tick.at:
            raise ValueError("need an earlier intention benefiting this person")

    @property
    def parties(self) -> Parties:
        impact = self.intention.forecast.impact
        act = impact.result.fact.case.act
        return Parties(act.event.scope, act.synthetic, act.observer, impact.person)


@dataclass(frozen=True, slots=True)
class Statement(Entry):
    author: str
    version: int

    def __post_init__(self) -> None:
        Entry.__post_init__(self)
        _key(self.author)
        if type(self.version) is not int or self.version < 1:
            raise ValueError("expected a positive version")


@dataclass(frozen=True, slots=True)
class Contact(Statement):
    """Pair-wide boundary. A positive statement covers one direct channel only."""
    parties: Parties
    stance: Stance
    channel: str | None = None

    def __post_init__(self) -> None:
        Statement.__post_init__(self)
        if self.author != self.parties.recipient or self.stance not in ("allow", "decline", "withdraw"):
            raise ValueError("only the recipient sets contact boundaries")
        if self.stance == "allow":
            if self.channel is None:
                raise ValueError("consent needs a channel")
            _key(self.channel)
        elif self.channel is not None:
            raise ValueError("a contact veto covers all direct channels")


@dataclass(frozen=True, slots=True)
class Assistance(Statement):
    """Recipient's position on receiving precisely the proposed material."""
    proposal: Proposal
    stance: Stance

    def __post_init__(self) -> None:
        Statement.__post_init__(self)
        if (self.author != self.proposal.parties.recipient or self.at <= self.proposal.known_at
                or self.stance not in ("allow", "decline", "withdraw")):
            raise ValueError("need the recipient's later position on this proposal")


@dataclass(frozen=True, slots=True)
class View:
    proposal: Proposal
    contact: Contact | None
    assistance: Assistance | None

    def __post_init__(self) -> None:
        if ((self.contact is not None and self.contact.parties != self.proposal.parties)
                or (self.assistance is not None and self.assistance.proposal != self.proposal)):
            raise ValueError("unrelated contact or assistance")

    @property
    def permission(self) -> Permission:
        rows = (self.contact, self.assistance)
        if any(r and r.stance == "decline" for r in rows):
            return "declined"
        if any(r and r.stance == "withdraw" for r in rows):
            return "withdrawn"
        if self.contact is None or self.assistance is None:
            return "unknown"
        if self.contact.channel != self.proposal.channel:
            return "other_channel"
        return "allowed"


@dataclass(frozen=True, slots=True)
class Answer(Statement):
    """Personal answer to the exact situation, independently attested by the host."""
    view: View
    choice: Choice
    voluntary: bool | None

    def __post_init__(self) -> None:
        Statement.__post_init__(self)
        if (self.author != self.view.proposal.parties.sender or self.choice not in ("refrain", "proceed")
                or (self.voluntary is not None and type(self.voluntary) is not bool)):
            raise ValueError("need the owner's personal answer")
        for item in (self.view.proposal, self.view.contact, self.view.assistance):
            if item is not None and item.known_at >= self.at:
                raise ValueError("cannot decide on future evidence")


@dataclass(frozen=True, slots=True)
class Decision:
    answer: Answer
    tick: Tick


@dataclass(frozen=True, slots=True)
class Report:
    view: View
    active: bool
    history: tuple[Decision, ...]
    current: Decision | None

    @property
    def compatible(self) -> bool:
        """Agreement in the research trace. Never an execution or delivery receipt."""
        return (self.active and self.view.permission == "allowed" and self.current is not None
                and self.current.answer.choice == "proceed")


T = TypeVar("T", bound=Statement)


def _versions(rows: Iterable[T], kind: type[T], cut: datetime, used: set[str]) -> list[T]:
    by_version: dict[int, T] = {}
    for item in rows:
        if type(item) is not kind:
            raise ValueError("wrong evidence type")
        if item.known_at < cut and by_version.setdefault(item.version, item) != item:
            raise ValueError("conflicting statements for one version")
    ordered = [by_version[v] for v in sorted(by_version)]
    for index, item in enumerate(ordered):
        if item.version != index + 1 or item.basis in used or (index and ordered[index - 1].known_at >= item.at):
            raise ValueError("need consecutive versions with separate grounds")
        used.add(item.basis)
    return ordered


@dataclass(frozen=True, slots=True)
class Frame:
    """Common time cut and evidence for attested answers and computed choices."""
    timeline: Timeline
    proposal: Proposal
    contacts: tuple[Contact, ...]
    assistance: tuple[Assistance, ...]
    end: datetime
    reserved: frozenset[str]

    @property
    def active(self) -> bool:
        return self.timeline.current == self.proposal.intention

    def view(self, at: datetime) -> View:
        contact = next((c for c in reversed(self.contacts) if c.known_at < at), None)
        position = next((a for a in reversed(self.assistance) if a.known_at < at), None)
        return View(self.proposal, contact, position)

    def opportunity(self, row: Statement, view: View, superseded: datetime) -> Tick | None:
        if view != self.view(row.at) or row.at >= self.end:
            raise ValueError("statement concerns a different or outdated situation")
        tick = next((t for t in self.timeline.clock if row.known_at < t.at), None)
        if tick is None or tick.at >= self.end or tick.trigger != "free" or superseded < tick.at:
            return None
        return tick if view == self.view(tick.at) else None


def prepare(timeline: Timeline, proposal: Proposal, contacts: Iterable[Contact],
            assistance: Iterable[Assistance]) -> Frame:
    cut = timeline.as_of
    if proposal.known_at >= cut or proposal.intention not in timeline.history or proposal.basis in timeline.reserved:
        raise ValueError("need an independent proposal about a recorded intention")
    end = next((f.known_at for f in timeline.forecasts if f.version > proposal.intention.forecast.version), cut)
    if proposal.known_at >= end:
        raise ValueError("cannot propose on a superseded intention")
    used = set(timeline.reserved) | {proposal.basis}
    boundaries = _versions(contacts, Contact, cut, used)
    positions = _versions(assistance, Assistance, cut, used)
    if (any(c.parties != proposal.parties for c in boundaries)
            or any(a.proposal != proposal for a in positions)):
        raise ValueError("foreign recipient, sender, source or proposal")
    return Frame(timeline, proposal, tuple(boundaries), tuple(positions), end, frozenset(used))


def replay(timeline: Timeline, proposal: Proposal, *, contacts: Iterable[Contact] = (),
           assistance: Iterable[Assistance] = (), answers: Iterable[Answer] = ()) -> Report:
    """Replay one proposal against a complete recipient and owner history at the same cut."""
    frame = prepare(timeline, proposal, contacts, assistance)
    cut = timeline.as_of
    personal = _versions(answers, Answer, cut, set(frame.reserved))
    history = []
    for i, answer in enumerate(personal):
        newer = personal[i + 1].known_at if i + 1 < len(personal) else cut
        tick = frame.opportunity(answer, answer.view, newer)
        if tick and answer.voluntary is True:
            history.append(Decision(answer, tick))

    latest = frame.view(cut)
    current = None
    if frame.active and history and history[-1].answer == personal[-1] and history[-1].answer.view == latest:
        current = history[-1]
    return Report(latest, frame.active, tuple(history), current)
