"""Opt-in private reconsideration of one recorded decision, independent of any outcome."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from ._journal import journal as read_journal
from .provenance import OpaqueId
from .reading_change import _key
from .reflection import _LINK, Decision, review_decision
from .state_store import SnapshotStore
from .value_conflicts import Edge, Plan, Situation, _compare, situation_binding

if TYPE_CHECKING:
    from .engine import BrainEngine

Focus = Literal["choice", "principle"]
Stance = Literal["open", "would_change", "stand_by", "set_aside"]
Status = Literal["available", "unverified", "disabled", "conflict", "incomplete"] | Stance


class DoubtEntry(BaseModel):
    """A host-owned note. It has no delivery, outcome, reward or action interface."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", revalidate_instances="always")
    version: Literal[1] = 1
    note_id: OpaqueId
    at: AwareDatetime
    decision_key: str
    previous: str
    focus: Focus
    stance: Stance
    text: str = Field(min_length=1, max_length=4096, pattern=r"\S", repr=False)
    alternative: Plan | None = None
    # A plan can be attractive even when the speaker stands by the other choice.
    drawn_to: Plan | None = Field(default=None, repr=False)
    imagined: str | None = Field(default=None, min_length=1, max_length=4096, pattern=r"\S", repr=False)
    principle: Edge | None = None
    seal: str

    @model_validator(mode="after")
    def _consistent(self) -> DoubtEntry:
        if (self.focus == "principle") != (self.principle is not None):
            raise ValueError("a principle question names the priority being reconsidered")
        if self.imagined is not None and self.alternative is None:
            raise ValueError("a counterfactual must name a recorded alternative")
        return self

    def digest(self) -> str:
        omitted = {"seal"} if self.drawn_to is not None else {"seal", "drawn_to"}
        return _key(self.decision_key, self.model_dump_json(exclude=omitted))


@dataclass(frozen=True, slots=True)
class DoubtView:
    status: Status
    chosen: Plan = ()
    options: tuple[Plan, ...] = ()
    priorities: tuple[Edge, ...] = ()
    executed: bool = False
    entries: tuple[DoubtEntry, ...] = field(default=(), repr=False)
    _key: str = field(default="", repr=False)
    _at: datetime | None = field(default=None, repr=False)
    _scene: tuple[str, str, str, str] | None = field(default=None, repr=False)

    def without_priority(self, situation: Situation, principle: Edge) -> tuple[Plan, ...]:
        """Explore dropping one priority in the original situation, without imposing its reverse."""
        if self._scene is None or principle not in self.priorities:
            raise ValueError("unknown priority")
        scope, observer, scene, binding = self._scene
        if situation_binding(scope, observer, scene, situation) != binding:
            raise ValueError("the options or assumptions have changed")
        return _compare(situation, tuple(p for p in self.priorities if p != principle)).possible

    def note(
        self, *, note_id: str, text: str, focus: Focus, stance: Stance = "open",
        alternative: Plan | None = None, imagined: str | None = None, principle: Edge | None = None,
        drawn_to: Plan | None = None,
    ) -> DoubtEntry:
        """Prepare a private entry only when a host has the speaker's own reflection."""
        if not self._key or self._at is None:
            raise ValueError("no verified decision")
        if not self.entries and stance != "open":
            raise ValueError("open a question before recording a position")
        if any(e.note_id == note_id for e in self.entries):
            raise ValueError("reuse the existing entry on retry")
        if alternative is not None and alternative not in self.options:
            raise ValueError("unknown alternative")
        if drawn_to is not None and drawn_to not in (self.chosen, *self.options):
            raise ValueError("unknown plan")
        if principle is not None and principle not in self.priorities:
            raise ValueError("unknown priority")
        entry = DoubtEntry(
            note_id=note_id, at=self._at, decision_key=self._key,
            previous=self.entries[-1].seal if self.entries else self._key,
            focus=focus, stance=stance, text=text, alternative=alternative,
            imagined=imagined, principle=principle, drawn_to=drawn_to, seal="",
        )
        return entry.model_copy(update={"seal": entry.digest()})


async def preview_doubt(
    brain: BrainEngine, scope_id: str, *, decision: Decision, observer_id: str,
    partner_id: str, context_id: str, journal: tuple[DoubtEntry, ...] = (),
) -> DoubtView:
    """Read one private thread. The supplied journal must be complete and ordered.

    A first question needs no proven harm, accumulated failures or newer decision.
    The host retains the journal and controls access. A chain detects inconsistent
    entries but cannot detect a host withholding the tail of its own journal.
    """
    invalid = DoubtView("unverified")
    if (observer_id, partner_id, context_id) != (
        decision.observer_id, decision.partner_id, decision.context_id,
    ) or decision.scope_key != _key(scope_id, "reflection"):
        return invalid
    if not isinstance(brain.store, SnapshotStore):
        raise RuntimeError("private reconsideration requires a read snapshot")
    async with brain.store.read_snapshot():
        now = brain.clock.now_utc().astimezone(UTC)
        report = await review_decision(brain, scope_id, decision)
        if report.status == "disabled":
            return DoubtView("disabled")
        if report.status not in ("ok", "unexecuted"):
            return invalid
        rows = await read_journal(brain.store, scope_id, observer_id, _LINK + decision.link(scope_id))
        deliveries = [r for r in rows if r["source"].get("delivery_id") == decision.delivery_id
                      and r["source"]["revision"] == decision.turn + 1]
        if len(deliveries) != 1:
            return invalid
        source = deliveries[0]["source"]
        reset = (await brain.store.get_expectation_state(scope_id) or {}).get("scene_cleared_at", 0)
        if source["revision"] <= reset:
            return invalid
    first = datetime.fromisoformat(source["occurred_at"])
    if first > now:
        return invalid
    key = _key(scope_id, "doubt1/" + decision._seal(scope_id) + "/" + source["source_id"])
    options = tuple(plan for plan, _ in decision.alternatives)
    seen: dict[str, DoubtEntry] = {}
    previous, last = key, first
    for entry in journal:
        if not isinstance(entry, DoubtEntry) or entry.decision_key != key or entry.seal != entry.digest():
            return invalid
        if entry.note_id in seen:
            if seen[entry.note_id] != entry:
                return DoubtView("conflict")
            continue
        if entry.previous != previous or (not seen and entry.stance != "open"):
            return DoubtView("incomplete")
        if (not last <= entry.at <= now
                or (entry.alternative is not None and entry.alternative not in options)
                or (entry.drawn_to is not None and entry.drawn_to not in (decision.plan, *options))
                or (entry.principle is not None and entry.principle not in decision.priorities)):
            return invalid
        seen[entry.note_id] = entry
        previous, last = entry.seal, entry.at
    entries = tuple(seen.values())
    return DoubtView(
        entries[-1].stance if entries else "available", decision.plan, options, decision.priorities,
        report.status == "ok", entries, key, now,
        (scope_id, observer_id, decision.scene_id, decision.binding),
    )
