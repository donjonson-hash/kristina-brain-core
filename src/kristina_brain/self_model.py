"""Local self-description, confirmed practice and aspiration. No personality inference."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Literal

from .authoring import _before, _values
from .authoring_ru import _clean
from .expectations import _validate_ids
from .reading_change import _eligible, _key
from .reflection import _GROUP, Decision, review_decision
from .value_conflicts import Plan, Situation, preview_value_conflict

if TYPE_CHECKING:
    from .engine import BrainEngine

Pattern = Literal["insufficient", "varies", "usually", "rarely"]
Status = Literal["ok", "disabled", "stale", "incomplete", "unverified"]
_LABEL, _KIND, _SEAL = "sm1.p.", "sm1.k.", "sm1.s."
_LIMIT = 64


@dataclass(frozen=True, slots=True)
class Practice:
    """Two comparable plans and host-defined Russian forms for one observable action."""

    doing: Plan
    skipping: Plan
    present: str
    infinitive: str
    condition: str

    def __post_init__(self) -> None:
        for plan in (self.doing, self.skipping):
            if not isinstance(plan, tuple) or not 1 <= len(plan) <= 2:
                raise ValueError("expected a base action and at most one addition")
            for key in plan:
                _validate_ids(action=key)
        if self.doing == self.skipping:
            raise ValueError("the two plans must be distinct")
        for phrase in (self.present, self.infinitive, self.condition):
            if (not isinstance(phrase, str) or not re.fullmatch(r"[а-яё][а-яё -]{1,71}", phrase)
                    or phrase.startswith("не ") or phrase != " ".join(phrase.split())):
                raise ValueError("supply short affirmative Russian forms")


def practice_context(scope_id: str, context_id: str, practice: Practice) -> str:
    """Bind the meaning of an action pair before preparing stage 13 decisions."""
    _validate_ids(context=context_id)
    return "practice." + _key(scope_id, context_id + "/" + json.dumps(asdict(practice), sort_keys=True))


def _keys(scope: str, observer: str, partner: str, context: str, practice: Practice) -> tuple[str, str]:
    _validate_ids(observer=observer, partner=partner, context=context)
    if not scope.strip() or observer == partner:
        raise ValueError("expected a scope and distinct participants")
    group = _key(scope, "/".join((observer, partner, practice_context(scope, context, practice))))
    return group, _key(scope, "self/" + group)


def statement_cues(
    scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    practice: Practice, delivery_id: str, text: str,
) -> list[str]:
    """Only for the actual delivered text. Statements and wishes have independent lifetimes."""
    _validate_ids(delivery_id=delivery_id)
    _, label = _keys(scope_id, observer_id, partner_id, context_id, practice)
    line = _clean(text).removesuffix(".")
    for tag, prefix in (("yes", ""), ("no", "не ")):
        act = f"{prefix}{practice.present}, {practice.condition}"
        aim = f"{prefix}{practice.infinitive}, {practice.condition}"
        forms = {
            f"я обычно {act}": "said",
            f"я хочу научиться {aim}": "wish",
            f"я больше не считаю, что обычно {act}": "drop_said",
            f"я отказываюсь от цели {aim}": "drop_wish",
        }
        for phrase, kind in forms.items():
            if line == _clean(phrase):
                code = kind + "." + tag
                return [_LABEL + label, _KIND + code, _SEAL + _key(scope_id, f"{label}/{delivery_id}/{code}")]
    return []


@dataclass(frozen=True, slots=True)
class Comparison:
    pattern: Pattern
    gap: bool | None
    goal: bool


def compare(said: bool | None, desired: bool | None, acts: tuple[bool | None, ...]) -> Comparison:
    """One value per distinct opportunity day. None is an unavailable comparison."""
    if any(x is not None and type(x) is not bool for x in (said, desired, *acts)):
        raise ValueError("expected True, False or None")
    last = [x for x in acts if x is not None][-4:]
    if len(last) < 3:
        return Comparison("insufficient", None, False)
    if max(last.count(True), last.count(False)) < 3:
        return Comparison("varies", None, False)
    regular = last.count(True) >= 3
    return Comparison("usually" if regular else "rarely", None if said is None else said != regular,
                      desired is not None and desired != regular)


@dataclass(frozen=True, slots=True)
class Statement:
    value: bool | None
    source: str
    revision: int


@dataclass(frozen=True, slots=True)
class Act:
    done: bool
    scene: str
    choice: str
    execution: str
    choice_revision: int
    day: date


@dataclass(frozen=True, slots=True)
class SelfView:
    status: Status
    revision: int
    turn: int
    binding: str = ""
    said: Statement | None = None
    desired: Statement | None = None
    evidence: tuple[Act, ...] = ()
    excluded: tuple[str, ...] = ()
    unexecuted: tuple[str, ...] = ()
    comparison: Comparison | None = None
    progress: tuple[bool, ...] = ()
    draft: str | None = None
    target: Plan | None = None

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str,
        context_id: str, practice: Practice, history: tuple[Decision, ...],
    ) -> bool:
        return self.status == "ok" and self == await preview_self_model(
            brain, scope_id, observer_id=observer_id, partner_id=partner_id,
            context_id=context_id, practice=practice, history=history,
        )


async def _read(
    brain: BrainEngine, scope: str, observer: str, group: str, label: str,
    practice: Practice, history: tuple[Decision, ...], revision: int, turn: int, now: datetime,
) -> SelfView:
    invalid = SelfView("unverified", revision, turn)
    missing = SelfView("incomplete", revision, turn)
    claims = await brain.store.find_memory_entries(scope, [_LABEL + label], limit=_LIMIT + 1)
    choices = await brain.store.find_memory_entries(scope, [_GROUP + group], limit=_LIMIT + 1)
    if max(len(choices), len(claims), len(history)) > _LIMIT:
        return missing
    # Revisions establish journal order. Late imports cannot reverse a correction
    # or count a choice made before an aspiration as subsequent practice.
    timeline = sorted((r["source"] for r in claims + choices), key=lambda s: s["revision"])
    if (timeline and datetime.fromisoformat(timeline[-1]["occurred_at"]) > now
            or any(not _before(a, b) for a, b in zip(timeline, timeline[1:], strict=False))):
        return invalid
    statements: dict[str, Statement] = {}
    for row in sorted(claims, key=lambda r: r["source"]["revision"]):
        source = row["source"]
        codes = _values(row, _KIND)
        if not _eligible(row, observer) or _values(row, _LABEL) != {label} or len(codes) != 1:
            return invalid
        code = codes.pop()
        kind, _, tag = code.partition(".")
        expected = _key(scope, f"{label}/{source['delivery_id']}/{code}")
        if (_values(row, _SEAL) != {expected} or tag not in ("yes", "no")
                or kind not in ("said", "wish", "drop_said", "drop_wish")):
            return invalid
        slot = kind.removeprefix("drop_")
        value = tag == "yes"
        if kind.startswith("drop_") and (slot not in statements or statements[slot].value != value):
            continue
        statements[slot] = Statement(None if kind.startswith("drop_") else value,
                                     source["source_id"], source["revision"])

    receipts = {d.delivery_id: d for d in history}
    if len(receipts) != len(history) or any(d.group(scope) != group for d in history):
        return invalid
    if len(choices) != len(history) or set(receipts) != {r["source"]["delivery_id"] for r in choices}:
        return missing
    scenes: dict[str, Act] = {}
    excluded: list[str] = []
    unexecuted: list[str] = []
    for row in sorted(choices, key=lambda r: r["source"]["revision"]):
        source = row["source"]
        decision = receipts[source["delivery_id"]]
        review = await review_decision(brain, scope, decision)
        if review.status == "unexecuted":
            unexecuted.append(source["source_id"])
            continue
        if review.status != "ok" or review.sources[0] != source["source_id"]:
            return invalid
        execution = await brain.store.get_memory_entry(scope, review.sources[1])
        if not execution:
            return invalid
        at = datetime.fromisoformat(execution["source"]["occurred_at"]).astimezone(UTC)
        if at > now:
            return invalid
        pair = {practice.doing, practice.skipping}
        available = {decision.plan, *(p for p, _ in decision.alternatives)}
        if (decision.plan not in pair or not pair <= available or at <= now - timedelta(days=30)):
            excluded.append(review.sources[1])
            continue
        scenes[decision.scene_id] = Act(decision.plan == practice.doing, decision.scene_id,
                                        review.sources[0], review.sources[1], source["revision"], at.date())
    days = {item.day: item for item in sorted(scenes.values(), key=lambda a: a.choice_revision)}
    evidence = tuple(sorted(days.values(), key=lambda a: a.choice_revision)[-4:])
    said, wish = statements.get("said"), statements.get("wish")
    desired = wish.value if wish else None
    result = compare(said.value if said else None, desired, tuple(x.done for x in evidence))
    progress = tuple(x.done == desired for x in evidence
                     if wish and desired is not None and x.choice_revision > wish.revision)
    draft, target = None, None
    if result.goal:
        target = practice.doing if desired else practice.skipping
        action = ("" if desired else "не ") + practice.infinitive
        draft = f"Попробовать {action}, {practice.condition} и есть возможность выбора."
    return SelfView("ok", revision, turn, label, said, wish, evidence, tuple(excluded),
                    tuple(unexecuted), result, progress, draft, target)


async def preview_self_model(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    practice: Practice, history: tuple[Decision, ...],
) -> SelfView:
    """Compare a scoped self-description with the last four comparable decision days."""
    group, label = _keys(scope_id, observer_id, partner_id, context_id, practice)
    if not (await brain.profile_for(scope_id)).memory_routing:
        return SelfView("disabled", 0, 0)
    revision = int((await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0))
    turn = int((await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0))
    now = brain.clock.now_utc()
    view = await _read(brain, scope_id, observer_id, group, label, practice, history, revision, turn, now)
    if (not (await brain.profile_for(scope_id)).memory_routing
            or revision != (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0)
            or turn != (await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0)):
        return SelfView("stale", revision, turn)
    return view


@dataclass(frozen=True, slots=True)
class Opportunity:
    status: Literal["consider", "no_goal", "unavailable", "conflict", "unverified", "stale"]
    plan: Plan | None = None
    text: str | None = None


async def preview_opportunity(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    practice: Practice, history: tuple[Decision, ...], scene_id: str, situation: Situation,
) -> Opportunity:
    """Offer a possible experiment only in a fresh scene where both actions remain available."""
    _validate_ids(scene_id=scene_id)
    if any(scene_id == d.scene_id for d in history):
        return Opportunity("unverified")
    model = await preview_self_model(
        brain, scope_id, observer_id=observer_id, partner_id=partner_id,
        context_id=context_id, practice=practice, history=history,
    )
    if model.status != "ok":
        return Opportunity("unverified")
    if not model.target:
        return Opportunity("no_goal")
    choice = await preview_value_conflict(
        brain, scope_id, observer_id=observer_id, scene_id=scene_id, situation=situation,
    )
    if choice.revision != model.revision or choice.turn != model.turn:
        return Opportunity("stale")
    if choice.result.status != "ok":
        return Opportunity("unavailable")
    if not {practice.doing, practice.skipping} <= {p.plan for p in choice.result.options}:
        return Opportunity("unavailable")
    if model.target not in choice.result.possible:
        return Opportunity("conflict")
    return Opportunity("consider", model.target, model.draft)
