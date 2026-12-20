"""Read the observer's journal and one optional scene. No choice or dispatch."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .alternatives import AlternativePreview, preview_alternatives
from .consequences import ConsequencePreview, preview_consequences
from .decision_bridge import DecisionBridge, bind_alternative
from .dignity import Breach, Dignity, Line, preview_dignity
from .doubt import DoubtEntry, DoubtView, preview_doubt
from .engine import BrainEngine
from .forecast_review import ForecastReview, review_forecast
from .future_self import Pledge, Question, View, preview_future
from .ideals import IdealView, preview_ideal
from .priority_revision import preview_priority
from .promises import Event
from .reflection import Decision, prepare_decision
from .self_forgiveness import Position, Statement, preview_position
from .value_conflicts import Plan, Situation, ValuePreview, preview_value_conflict


@dataclass(frozen=True, slots=True)
class Scene:
    partner_id: str
    context_id: str
    scene_id: str
    action: str = field(repr=False)
    situation: Situation


@dataclass(frozen=True, slots=True)
class Context:
    """Receipts cover the full observer journal, even for a single question."""
    question: Question | None = None
    decisions: tuple[Decision, ...] = ()
    writings: Mapping[str, str] = field(default_factory=dict, repr=False)
    pledges: Mapping[str, Pledge] = field(default_factory=dict)
    events: tuple[Event, ...] = ()
    scene: Scene | None = None
    decision: Decision | None = None
    doubts: tuple[DoubtEntry, ...] = ()
    breach_origin: str | None = None
    statements: tuple[Statement, ...] = ()
    lines: tuple[Line, ...] = ()
    bridge: DecisionBridge | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "writings", MappingProxyType(dict(self.writings)))
        object.__setattr__(self, "pledges", MappingProxyType(dict(self.pledges)))
        for name in ("decisions", "events", "doubts", "statements", "lines"):
            if not isinstance(getattr(self, name), tuple):
                raise ValueError("expected immutable journal sequences")
        if self.question is None and (self.pledges or self.events or self.breach_origin is not None):
            raise ValueError("a promise journal requires a question")
        if self.scene and self.question and self.scene.partner_id != self.question.partner:
            raise ValueError("different scene and question partners")
        if self.decision is not None and self.decision not in self.decisions:
            raise ValueError("the selected decision must belong to the history")
        if self.decision is None and (self.bridge or self.doubts or (self.lines and self.breach_origin is None)):
            raise ValueError("missing decision or incident")
        if self.breach_origin is None and self.statements:
            raise ValueError("missing breach origin")
        if self.breach_origin is not None and self.decision is not None:
            raise ValueError("select one act for the dignity journal")


@dataclass(frozen=True, slots=True)
class Perspective:
    future: View | None = None
    values: ValuePreview | None = None
    consequences: ConsequencePreview | None = None
    alternatives: AlternativePreview | None = None
    ideal: IdealView | None = None
    doubt: DoubtView | None = None
    position: Position | None = None
    dignity: Dignity | None = None
    forecast: ForecastReview | None = None


@dataclass(frozen=True, slots=True)
class Selection:
    """Keep both records for a real delivery. Neither is a permission to act."""
    decision: Decision
    bridge: DecisionBridge


async def prepare_selection(
    brain: BrainEngine, scope_id: str, observer_id: str, context: Context, view: Perspective, *,
    selected_index: int, plan: Plan, condition_id: str, delivery_id: str, input_source_id: str | None = None,
) -> Selection:
    """Bind an explicit host mapping. Neither ranking supplies an implicit selection."""
    scene, values, outcomes = context.scene, view.values, view.consequences
    if (scene is None or values is None or values.result.status != "ok"
            or outcomes is None or outcomes.status != "ok"
            or view != await read_context(brain, scope_id, observer_id, context)):
        raise ValueError("expected a current scene with grounded alternatives and values")
    if delivery_id in context.writings or any(d.delivery_id == delivery_id for d in context.decisions):
        raise ValueError("delivery already recorded")
    history = tuple(d for d in context.decisions if (d.observer_id, d.partner_id, d.context_id)
                    == (observer_id, scene.partner_id, scene.context_id))
    priority = await preview_priority(
        brain, scope_id, observer_id=observer_id, partner_id=scene.partner_id, context_id=scene.context_id,
        history=history, scene_id=scene.scene_id, situation=scene.situation,
    )
    if (priority.status != "ok" or priority.scene_key != values.binding
            or priority.turn != values.turn or priority.revision != values.revision):
        raise ValueError("missing or stale local priorities")
    decision = await prepare_decision(
        brain, scope_id, observer_id=observer_id, partner_id=scene.partner_id, context_id=scene.context_id,
        scene_id=scene.scene_id, delivery_id=delivery_id, situation=scene.situation, plan=plan,
        priority=priority, history=history,
    )
    bridge = await bind_alternative(
        brain, scope_id, view=outcomes, action=scene.action, selected_index=selected_index,
        condition_id=condition_id, situation=scene.situation, plan=plan, decision=decision,
        input_source_id=input_source_id,
    )
    if bridge is None:
        raise ValueError("unverified alternative or input")
    return Selection(decision, bridge)


async def read_context(brain: BrainEngine, scope_id: str, observer_id: str, context: Context) -> Perspective:
    """The caller fences the combined read. Individual previews own their snapshots."""
    memory = await brain.store.get_expectation_state(scope_id) or {}
    if memory.get("source_heads", {}).get("observer_id") not in (None, observer_id):
        raise ValueError("different observer")
    c = context
    future = position = dignity = doubt = forecast = None
    if c.question is not None:
        future = await preview_future(
            brain, scope_id, observer_id=observer_id, question=c.question, decisions=c.decisions,
            writings=c.writings, pledges=c.pledges, events=c.events,
        )
        if future.status != "ok":
            raise ValueError(f"promise journal: {future.status}")
        ideal = future.portrait
        if c.breach_origin is not None:
            position = await preview_position(
                brain, scope_id, observer_id=observer_id, question=c.question, decisions=c.decisions,
                writings=c.writings, pledges=c.pledges, events=c.events,
                origin=c.breach_origin, statements=c.statements,
            )
            if position.status != "ok":
                raise ValueError(f"breach journal: {position.status}")
            breach = Breach(c.question, c.breach_origin, tuple(c.writings.items()),
                            tuple(c.pledges.items()), c.events, c.statements, c.decisions)
            dignity = await preview_dignity(brain, scope_id, observer_id=observer_id,
                                            partner_id=c.question.partner, case=breach, lines=c.lines)
    else:
        ideal = await preview_ideal(brain, scope_id, observer_id=observer_id,
                                    decisions=c.decisions, writings=c.writings)
        if ideal.status != "ok" or any(entry.kind == "promise" for entry in ideal.history):
            raise ValueError("expected complete decisions, writings and promise receipts")

    d = c.decision
    if d is not None:
        if c.bridge is not None:
            if not await c.bridge.is_recorded(brain, scope_id, d):
                raise ValueError("unverified delivery")
            forecast = await review_forecast(
                brain, scope_id, observer_id=observer_id, partner_id=d.partner_id, context_id=d.context_id,
                scene_id=d.scene_id, delivery_id=d.delivery_id,
            )
            if forecast.status == "stale":
                raise ValueError("stale response forecast")
        doubt = await preview_doubt(brain, scope_id, observer_id=observer_id, partner_id=d.partner_id,
                                    context_id=d.context_id, decision=d, journal=c.doubts)
        if doubt.status in ("unverified", "conflict", "incomplete", "disabled"):
            raise ValueError(f"doubt journal: {doubt.status}")
        if doubt.executed or c.lines:
            dignity = await preview_dignity(brain, scope_id, observer_id=observer_id,
                                            partner_id=d.partner_id, case=d, lines=c.lines)
    if dignity is not None and dignity.status != "ok":
        raise ValueError(f"dignity journal: {dignity.status}")

    values = consequences = alternatives = None
    scene = c.scene
    if scene is not None:
        values = await preview_value_conflict(brain, scope_id, observer_id=observer_id,
                                              scene_id=scene.scene_id, situation=scene.situation)
        consequences = await preview_consequences(
            brain, scope_id, observer_id=observer_id, partner_id=scene.partner_id,
            context_id=scene.context_id, scene_id=scene.scene_id, action=scene.action,
        )
        # An aligned original can have a valid review without a forecast branch.
        alternatives = consequences.alternatives or await preview_alternatives(
            brain, scope_id, observer_id=observer_id, scene_id=scene.scene_id, action=scene.action,
        )
        if "stale" in (values.result.status, consequences.status, alternatives.review.status):
            raise ValueError("stale scene")
    return Perspective(future, values, consequences, alternatives, ideal, doubt, position, dignity, forecast)
