"""Read-only proposals from repeated outcomes. A proposal is never a goal or a delivery."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .authoring import _before, _values
from .authoring_ru import _clean
from .expectations import _validate_ids
from .reading_change import _eligible, _key
from .reflection import Decision, Effects, _better, _sources, review_decision
from .self_model import Practice, SelfView, _keys, preview_self_model
from .value_conflicts import VALUES, Plan, Situation, ValuePreview, preview_value_conflict

if TYPE_CHECKING:
    from .engine import BrainEngine

_LABEL, _MODE, _SEAL = "cc1.p.", "cc1.m.", "cc1.s."
_LIMIT = 64
Action = Literal["try_change", "keep", "defer"]


def boundary_cues(
    scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    practice: Practice, delivery_id: str, text: str,
) -> list[str]:
    """Recognize a delivered decision to close or reopen this question, not a wish."""
    _validate_ids(delivery_id=delivery_id)
    _, label = _keys(scope_id, observer_id, partner_id, context_id, practice)
    topic = f"стоит ли {practice.infinitive}, {practice.condition}"
    for mode, prefix in (("close", "я не хочу обсуждать"), ("open", "я снова готова обсудить")):
        if _clean(text).removesuffix(".") == _clean(f"{prefix}, {topic}"):
            return [_LABEL + label, _MODE + mode, _SEAL + _key(scope_id, f"{label}/{delivery_id}/{mode}")]
    return []


async def _boundary(brain: BrainEngine, scope: str, observer: str, label: str) -> tuple[str, str]:
    rows = await brain.store.find_memory_entries(scope, [_LABEL + label], limit=_LIMIT + 1)
    if len(rows) > _LIMIT:
        return "incomplete", ""
    previous = None
    state = ("open", "")
    for row in sorted(rows, key=lambda r: r["source"]["revision"]):
        source = row["source"]
        modes = _values(row, _MODE)
        if (not _eligible(row, observer) or _values(row, _LABEL) != {label}
                or len(modes) != 1 or not modes <= {"close", "open"}
                or (previous and not _before(previous, source))
                or datetime.fromisoformat(source["occurred_at"]) > brain.clock.now_utc()):
            return "unverified", ""
        mode = modes.pop()
        if _values(row, _SEAL) != {_key(scope, f"{label}/{source['delivery_id']}/{mode}")}:
            return "unverified", ""
        previous = source
        state = (mode, source["source_id"])
    return state


@dataclass(frozen=True, slots=True)
class Assessment:
    action: Action
    reason: str
    values: tuple[str, ...] = ()


def _assess(
    usual: tuple[Effects, ...], other: tuple[Effects, ...], base: Effects, trial: Effects,
    winner: Literal["base", "trial"] | None,
) -> Assessment:
    """Inputs are verified, complete-case practice windows from stages 12–14."""
    if any(None in row for row in (*usual, *other, base, trial)):
        return Assessment("defer", "unknown")
    losses = tuple(i for i in range(len(VALUES)) if sum(row[i] == -1 for row in usual) >= 2)
    targets = tuple(VALUES[i] for i in losses)
    if losses:
        if any(-1 in row or any(row[i] != 1 for i in losses) for row in other):
            return Assessment("defer", "counterexample", targets)
        if (winner != "trial" or -1 in trial or not _better(trial, base)
                or any(trial[i] != 1 or base[i] == 1 for i in losses)):
            return Assessment("defer", "no_clear_improvement", targets)
        return Assessment("try_change", "repeated_loss", targets)
    gains = tuple(name for i, name in enumerate(VALUES) if sum(row[i] == 1 for row in usual) >= 2)
    if gains and not any(-1 in row for row in usual) and -1 not in base and winner == "base":
        return Assessment("keep", "repeated_gain", gains)
    return Assessment("defer", "no_clear_pattern")


@dataclass(frozen=True, slots=True)
class Evidence:
    scene: str
    plan: Plan
    observed: Effects
    sources: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ChangePreview:
    revision: int
    turn: int
    practice_key: str
    scene_key: str
    assessment: Assessment
    boundary_source: str = ""
    evidence: tuple[Evidence, ...] = ()
    plan: Plan | None = None
    forecast: Effects = ()
    draft: str | None = None

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
        practice: Practice, history: tuple[Decision, ...], scene_id: str, situation: Situation,
    ) -> bool:
        return self.plan is not None and self == await preview_change(
            brain, scope_id, observer_id=observer_id, partner_id=partner_id, context_id=context_id,
            practice=practice, history=history, scene_id=scene_id, situation=situation,
        )


async def _evaluate(
    brain: BrainEngine, scope: str, model: SelfView, scene: ValuePreview,
    practice: Practice, history: tuple[Decision, ...], preview: ChangePreview,
) -> ChangePreview:
    def defer(reason: str) -> ChangePreview:
        return replace(preview, assessment=Assessment("defer", reason))

    if model.desired is not None:
        return defer("withdrawn" if model.desired.value is None else "explicit_wish")
    if not model.comparison or model.comparison.pattern not in ("usually", "rarely"):
        return defer("unstable")
    doing = model.comparison.pattern == "usually"
    base, trial = (practice.doing, practice.skipping) if doing else (practice.skipping, practice.doing)
    options = {o.plan: o.effects for o in scene.result.options}
    if scene.result.status != "ok" or base not in options or trial not in options:
        return defer("unavailable")
    receipts = {d.turn + 1: d for d in history}
    grounds = _sources(scene)
    priorities = tuple((b.higher, b.lower) for b in scene.basis if b.lower is not None)
    evidence = []
    for act in model.evidence:
        d = receipts[act.choice_revision]
        if d.grounds != grounds or d.priorities != priorities:
            return defer("basis_changed")
        review = await review_decision(brain, scope, d)
        if review.status != "ok" or review.sources[:2] != (act.choice, act.execution):
            return defer("unverified")
        # Execution times were checked by the self-model. A later outcome may be future-dated.
        for source_id in review.sources[2:]:
            entry = await brain.store.get_memory_entry(scope, source_id)
            if not entry or datetime.fromisoformat(entry["source"]["occurred_at"]) > brain.clock.now_utc():
                return defer("unverified")
        evidence.append(Evidence(act.scene, d.plan, review.observed, review.sources))
    best = scene.result.recommended
    result = _assess(
        tuple(e.observed for e in evidence if e.plan == base),
        tuple(e.observed for e in evidence if e.plan == trial),
        options[base], options[trial], "base" if best == base else "trial" if best == trial else None,
    )
    preview = replace(preview, assessment=result, evidence=tuple(evidence))
    if result.action == "defer":
        return preview
    change = result.action == "try_change"
    plan = trial if change else base
    verb = ("" if plan == practice.doing else "не ") + practice.infinitive
    prefix = "Попробовать один раз" if change else "Сохранить привычный выбор и"
    return replace(preview, plan=plan, forecast=options[plan], draft=f"{prefix} {verb}, {practice.condition}?")


async def preview_change(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    practice: Practice, history: tuple[Decision, ...], scene_id: str, situation: Situation,
) -> ChangePreview:
    """Inspect the next scene. The caller may always choose differently or do nothing."""
    _validate_ids(scene_id=scene_id)
    model = await preview_self_model(
        brain, scope_id, observer_id=observer_id, partner_id=partner_id,
        context_id=context_id, practice=practice, history=history,
    )
    blank = ChangePreview(model.revision, model.turn, model.binding, "", Assessment("defer", model.status))
    if model.status != "ok":
        return blank
    if any(d.scene_id == scene_id for d in history):
        return replace(blank, assessment=Assessment("defer", "reused_scene"))
    mode, source = await _boundary(brain, scope_id, observer_id, model.binding)
    stale = replace(blank, assessment=Assessment("defer", "stale"))
    if mode == "open":
        scene = await preview_value_conflict(
            brain, scope_id, observer_id=observer_id, scene_id=scene_id, situation=situation,
        )
        if (scene.revision, scene.turn) != (model.revision, model.turn) or scene.result.status == "stale":
            return stale
        result = await _evaluate(brain, scope_id, model, scene, practice, history,
                                 replace(blank, scene_key=scene.binding, boundary_source=source))
    else:
        result = replace(blank, boundary_source=source, assessment=Assessment("defer", "closed" if mode == "close" else mode))
    if not await model.is_current(brain, scope_id, observer_id=observer_id, partner_id=partner_id,
                                  context_id=context_id, practice=practice, history=history):
        return stale
    return result
