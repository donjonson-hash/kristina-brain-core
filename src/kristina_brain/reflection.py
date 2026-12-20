"""Read-only review of a confirmed act, its frozen forecasts and later evidence."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from ._journal import journal
from .authoring import _before, _values
from .clarification import _observed
from .expectations import _validate_ids
from .reading_change import _eligible, _key
from .value_conflicts import VALUES, Comparison, Edge, Plan, Situation, ValuePreview, _compare, preview_value_conflict

if TYPE_CHECKING:
    from .engine import BrainEngine
    from .priority_revision import PriorityView

Effects = tuple[int | None, ...]
Signal = Literal["pending", "partial", "mixed", "satisfaction", "regret", "neutral"]
Status = Literal["ok", "unexecuted", "unverified", "conflict", "incomplete", "stale", "disabled"]
_LINK, _GROUP, _ROLE, _SEAL, _RESULT = "rf1.l.", "rf1.g.", "rf1.r.", "rf1.s.", "rf1.v."
_CODES = {-1: "m", 0: "z", 1: "p", None: "u"}
_DECODE = {code: value for value, code in _CODES.items()}


def _check(values: Effects) -> None:
    if not isinstance(values, tuple) or len(values) != len(VALUES) or any(
        x is not None and (type(x) is not int or x not in _CODES) for x in values
    ):
        raise ValueError("expected four effects in -1, 0, 1 or None")


def _better(candidate: Effects, baseline: Effects) -> bool:
    return (None not in candidate and None not in baseline and candidate != baseline
            and all(x is not None and y is not None and x >= y
                    for x, y in zip(candidate, baseline, strict=True)))


@dataclass(frozen=True, slots=True)
class Appraisal:
    """Signals describe value outcomes, not a claim about subjective feelings."""

    signal: Signal
    gains: tuple[str, ...]
    losses: tuple[str, ...]
    unknown: tuple[str, ...]
    shortfalls: tuple[str, ...]
    improvements: tuple[str, ...]
    better_forecasts: tuple[int, ...]


def appraise(chosen: Effects, observed: Effects, alternatives: tuple[Effects, ...]) -> Appraisal:
    for effects in (chosen, observed, *alternatives):
        _check(effects)
    gains = tuple(k for k, x in zip(VALUES, observed, strict=True) if x == 1)
    losses = tuple(k for k, x in zip(VALUES, observed, strict=True) if x == -1)
    unknown = tuple(k for k, x in zip(VALUES, observed, strict=True) if x is None)
    known = [(k, a, b) for k, a, b in zip(VALUES, chosen, observed, strict=True) if a is not None and b is not None]
    signal: Signal
    if unknown:
        signal = "pending" if len(unknown) == len(VALUES) else "partial"
    elif gains and losses:
        signal = "mixed"
    elif losses:
        signal = "regret"
    else:
        signal = "satisfaction" if gains else "neutral"
    return Appraisal(
        signal, gains, losses, unknown,
        tuple(k for k, a, b in known if b < a), tuple(k for k, a, b in known if b > a),
        tuple(i for i, candidate in enumerate(alternatives) if _better(candidate, chosen)),
    )


class PriorityTrace(BaseModel):
    """Versioned local ranking evidence. Refer to the two conflicts without copying their entire histories."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    version: Literal[1] = 1
    original: tuple[Edge, ...]
    pair: Edge | None
    priority_sources: tuple[str, ...]
    conflict_sources: tuple[tuple[str, ...], ...]
    statements: tuple[tuple[str, str], ...]
    source_binding: str = ""


class Decision(BaseModel):
    """Host-held snapshot. Keep model_dump_json() for later verification in the same scope."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    scope_key: str
    observer_id: str
    partner_id: str
    context_id: str
    scene_id: str
    delivery_id: str
    turn: int
    revision: int
    binding: str
    plan: Plan
    forecast: Effects
    alternatives: tuple[tuple[Plan, Effects], ...]
    priorities: tuple[Edge, ...]
    decisive: tuple[Edge, ...]
    grounds: tuple[str, ...]
    priority_trace: PriorityTrace | None = None

    def link(self, scope_id: str) -> str:
        if self.scope_key != _key(scope_id, "reflection"):
            raise ValueError("decision belongs to another scope")
        return _key(scope_id, self.delivery_id)

    def group(self, scope_id: str) -> str:
        return _key(scope_id, "/".join((self.observer_id, self.partner_id, self.context_id)))

    def _seal(self, scope_id: str) -> str:
        # Existing rf1 receipts predate priority_trace and must still verify byte for byte.
        return _key(scope_id, self.model_dump_json(exclude_none=True))

    def _tags(self, scope_id: str, role: str) -> list[str]:
        return [_LINK + self.link(scope_id), _SEAL + self._seal(scope_id), _ROLE + role]

    async def is_current(self, brain: BrainEngine, scope_id: str, situation: Situation) -> bool:
        if self.scope_key != _key(scope_id, "reflection"):
            return False
        view = await preview_value_conflict(
            brain, scope_id, observer_id=self.observer_id, scene_id=self.scene_id, situation=situation,
        )
        if (view.result.status != "ok" or self.binding != view.binding or self.turn != view.turn
                or self.revision != view.revision or self.grounds != _sources(view)):
            return False
        original = tuple((b.higher, b.lower) for b in view.basis if b.lower)
        result = view.result
        if self.priority_trace is None:
            if self.priorities != original:
                return False
        else:
            from .priority_revision import _verify_trace

            if (self.priority_trace.original != original or not await _verify_trace(brain, scope_id, self)
                    or not await view.is_current(brain, scope_id, observer_id=self.observer_id,
                                                 scene_id=self.scene_id, situation=situation)):
                return False
            result = _compare(situation, self.priorities)
        return (self.decisive == _decisive(situation, result, self.plan, self.priorities)
                and any(o.plan == self.plan and o.effects == self.forecast for o in result.options)
                and self.alternatives == tuple((o.plan, o.effects) for o in result.options if o.plan != self.plan))

    def delivery_cues(self, scope_id: str) -> list[str]:
        return [*self._tags(scope_id, "decision"), _GROUP + self.group(scope_id)]

    def execution_cues(self, scope_id: str, *, executed: Plan) -> list[str]:
        if executed != self.plan:
            raise ValueError("execution does not match the recorded decision")
        return self._tags(scope_id, "execution")

    def outcome_cues(self, scope_id: str, *, effects: Effects) -> list[str]:
        _check(effects)
        return [*self._tags(scope_id, "outcome"), _RESULT + "".join(_CODES[x] for x in effects)]


def _sources(view: ValuePreview) -> tuple[str, ...]:
    return tuple(sorted({source.source_id for b in view.basis for g in b.grounds
                         for source in (g.statement, g.experience) if source is not None}))


def _decisive(situation: Situation, result: Comparison, plan: Plan, edges: tuple[Edge, ...]) -> tuple[Edge, ...]:
    # A deliberately ignored recommendation cannot supply evidence against the rule behind it.
    if result.recommended != plan:
        return ()
    return tuple(e for e in edges if _compare(situation, tuple(k for k in edges if k != e)).possible
                 != result.possible)


async def prepare_decision(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    scene_id: str, delivery_id: str, situation: Situation, plan: Plan,
    priority: PriorityView | None = None, history: tuple[Decision, ...] = (),
) -> Decision:
    """Freeze the actual selection before delivery, even when the advisory ranking differs."""
    _validate_ids(partner_id=partner_id, context_id=context_id, delivery_id=delivery_id)
    if partner_id == observer_id:
        raise ValueError("the observer cannot confirm its own act")
    view = await preview_value_conflict(
        brain, scope_id, observer_id=observer_id, scene_id=scene_id, situation=situation,
    )
    chosen = next((o for o in view.result.options if o.plan == plan), None)
    if not chosen or view.result.status != "ok":
        raise ValueError("a currently feasible choice with supported values is required")
    priorities = tuple((b.higher, b.lower) for b in view.basis if b.lower is not None)
    if history and priority is None:
        raise ValueError("history requires an explicit priority view")
    comparison = view.result
    if priority is not None:
        if (priority.revision != view.revision or priority.turn != view.turn or not await priority.is_current(
            brain, scope_id, observer_id=observer_id, partner_id=partner_id, context_id=context_id,
            history=history, scene_id=scene_id, situation=situation,
        )):
            raise ValueError("a current priority view with verified history is required")
        priorities = priority.active
        comparison = _compare(situation, priorities)
    decision = Decision(
        scope_key=_key(scope_id, "reflection"),
        observer_id=observer_id, partner_id=partner_id, context_id=context_id,
        scene_id=scene_id, delivery_id=delivery_id, turn=view.turn, revision=view.revision,
        binding=view.binding, plan=plan, forecast=chosen.effects,
        alternatives=tuple((o.plan, o.effects) for o in view.result.options if o.plan != plan),
        priorities=priorities, decisive=_decisive(situation, comparison, plan, priorities), grounds=_sources(view),
    )
    if priority is not None:
        from .priority_revision import _attach_trace

        decision = await _attach_trace(brain, scope_id, decision, priority)
        if not await view.is_current(brain, scope_id, observer_id=observer_id, scene_id=scene_id, situation=situation):
            raise ValueError("priority evidence changed while preparing the decision")
    return decision


@dataclass(frozen=True, slots=True)
class Reflection:
    status: Status
    revision: int
    sources: tuple[str, ...] = ()
    observed: Effects = ()
    appraisal: Appraisal | None = None
    missed: tuple[Plan, ...] = ()
    tensions: tuple[Edge, ...] = ()
    seek: tuple[str, ...] = ()
    decision_key: str = ""

    async def is_current(self, brain: BrainEngine, scope_id: str, decision: Decision) -> bool:
        return self.status == "ok" and self == await review_decision(brain, scope_id, decision)


def _evaluate(decision: Decision, revision: int, sources: tuple[str, ...], observed: Effects, seal: str) -> Reflection:
    comparison = appraise(decision.forecast, observed, tuple(v for _, v in decision.alternatives))
    missed = tuple(decision.alternatives[i][0] for i in comparison.better_forecasts)
    tensions: list[Edge] = []
    seek: tuple[str, ...] = ()
    if not comparison.unknown:
        seek = tuple(k for k in VALUES if k in comparison.losses or k in comparison.shortfalls)
        for high, low in decision.decisive:
            if high not in comparison.gains or low not in comparison.losses:
                continue
            h, low_index = VALUES.index(high), VALUES.index(low)
            a, b = decision.forecast[h], decision.forecast[low_index]
            if a is None or b is None:
                continue
            for _, vector in decision.alternatives:
                other_high, other_low = vector[h], vector[low_index]
                if other_high is not None and other_low is not None and other_high < a and other_low > b:
                    tensions.append((high, low))
                    break
    return Reflection("ok", revision, sources, observed, comparison, missed, tuple(tensions), seek, seal)


async def _review(brain: BrainEngine, scope: str, d: Decision, rev: int) -> Reflection:
    invalid = Reflection("unverified", rev)
    if d.scope_key != _key(scope, "reflection"):
        return invalid
    rows = await journal(brain.store, scope, d.observer_id, _LINK + d.link(scope))
    if not rows:
        return invalid
    rows.sort(key=lambda row: row["source"]["revision"])
    # A receipt dated after the replay clock cannot establish even an unexecuted act.
    if datetime.fromisoformat(rows[-1]["source"]["occurred_at"]) > brain.clock.now_utc():
        return invalid
    seal = d._seal(scope)
    for row in rows:
        if _values(row, _SEAL) != {seal} or _values(row, _LINK) != {d.link(scope)}:
            return invalid
    first = rows[0]
    sent = first["source"]
    if (not _eligible(first, d.observer_id) or sent["delivery_id"] != d.delivery_id
            or sent["revision"] != d.turn + 1 or _values(first, _ROLE) != {"decision"}
            or _values(first, _GROUP) != {d.group(scope)} or _values(first, _RESULT)):
        return invalid
    grounds = await brain.store.find_memory_entries(scope, (), source_ids=d.grounds, limit=len(d.grounds))
    if (not grounds or len(grounds) != len(d.grounds)
            or any(not _eligible(g, d.observer_id) or not _before(g["source"], sent) for g in grounds)):
        return invalid
    if d.priority_trace is not None:
        from .priority_revision import _verify_trace

        if not await _verify_trace(brain, scope, d, sent):
            return invalid
    if len(rows) == 1:
        return Reflection("unexecuted", rev)
    previous = sent
    actual: list[int | None] = [None] * len(VALUES)
    for index, row in enumerate(rows[1:]):
        source = row["source"]
        if (not _observed(row, d.observer_id, d.partner_id) or not _before(previous, source)
                or _values(row, _GROUP)):
            return invalid
        previous = source
        codes = _values(row, _RESULT)
        if index == 0:
            if source["kind"] != "confirmed" or _values(row, _ROLE) != {"execution"} or codes:
                return invalid
            continue
        if _values(row, _ROLE) != {"outcome"} or len(codes) != 1:
            return invalid
        code = codes.pop()
        if len(code) != len(VALUES) or any(char not in _DECODE for char in code):
            return invalid
        for i, char in enumerate(code):
            value = _DECODE[char]
            if value is not None:
                if actual[i] is not None and actual[i] != value:
                    return Reflection("conflict", rev)
                actual[i] = value
    return _evaluate(d, rev, tuple(r["source"]["source_id"] for r in rows), tuple(actual), seal)


async def review_decision(brain: BrainEngine, scope_id: str, decision: Decision) -> Reflection:
    if not (await brain.profile_for(scope_id)).memory_routing:
        return Reflection("disabled", 0)
    revision = int((await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0))
    result = await _review(brain, scope_id, decision, revision)
    if (not (await brain.profile_for(scope_id)).memory_routing
            or revision != (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0)):
        return Reflection("stale", revision)
    return result


@dataclass(frozen=True, slots=True)
class Reconsideration:
    status: Literal["ok", "insufficient", "unverified", "stale"]
    original: tuple[Plan, ...] = ()
    reconsider: tuple[Edge, ...] = ()
    possible: tuple[Plan, ...] = ()
    sources: tuple[str, ...] = ()
    binding: str = ""

    @property
    def recommended(self) -> Plan | None:
        return self.possible[0] if len(self.possible) == 1 else None


async def reconsider(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    scene_id: str, situation: Situation, history: tuple[Decision, ...],
) -> Reconsideration:
    """Stress-test the current choice without changing any conviction or creating a job."""
    invalid = Reconsideration("unverified")
    if len(history) != 2:
        return Reconsideration("insufficient")
    a, b = history
    if (any(d.scope_key != _key(scope_id, "reflection") for d in history)
            or len({scene_id, a.scene_id, b.scene_id}) != 3 or a.delivery_id == b.delivery_id or a.turn >= b.turn
            or any((d.observer_id, d.partner_id, d.context_id) != (observer_id, partner_id, context_id)
                   for d in history)):
        return invalid
    view = await preview_value_conflict(
        brain, scope_id, observer_id=observer_id, scene_id=scene_id, situation=situation,
    )
    if view.result.status != "ok":
        return invalid
    # No cherry-picking. Include the most recent decision even if it has no confirmed outcome yet.
    latest = await brain.store.find_memory_entries(scope_id, [_GROUP + a.group(scope_id)], limit=2)
    if [row["source"]["delivery_id"] for row in latest] != [b.delivery_id, a.delivery_id]:
        return invalid
    reviews = [await review_decision(brain, scope_id, d) for d in history]
    if not await view.is_current(brain, scope_id, observer_id=observer_id, scene_id=scene_id, situation=situation):
        return Reconsideration("stale")
    if any(r.status not in ("ok", "unexecuted") for r in reviews):
        return invalid
    if any(not r.appraisal or r.appraisal.unknown for r in reviews):
        return Reconsideration("insufficient")
    last = await brain.store.get_memory_entry(scope_id, reviews[0].sources[-1])
    if not last or not _before(last["source"], latest[0]["source"]):
        return invalid
    if any(d.grounds != _sources(view) for d in history):
        return Reconsideration("stale")
    edges = tuple((g.higher, g.lower) for g in view.basis if g.lower is not None)
    repeated = tuple(edge for edge in edges if all(edge in r.tensions for r in reviews))
    # Include the original order among the possibilities. Withholding an edge never asserts its reverse.
    new = _compare(situation, tuple(e for e in edges if e not in repeated)) if repeated else view.result
    if ((await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0) != view.revision
            or (await brain.store.get_dialogue_state(scope_id) or {}).get("revision", 0) != view.turn):
        return Reconsideration("stale")
    return Reconsideration("ok", view.result.possible, repeated, new.possible,
                           tuple(s for review in reviews for s in review.sources), view.binding)


@dataclass(frozen=True, slots=True)
class IntentionDraft:
    """Only an actually expressed commitment can be entered in prospective memory."""

    text: str
    key: str
    observer: str
    partner: str
    context: str
    focus: tuple[str, ...]

    @property
    def requires(self) -> list[dict[str, str]]:
        return [
            dict(subject=self.observer, relation="decision", value=self.context),
            dict(subject=self.observer, relation="partner", value=self.partner),
            dict(subject=self.observer, relation="revisit", value=self.key),
        ]

    @property
    def target(self) -> dict[str, str]:
        return dict(subject=self.observer, relation="reviewed", value=self.key)


async def draft_intention(brain: BrainEngine, scope_id: str, decision: Decision) -> IntentionDraft | None:
    """Return a possible next-time check. No forecast about an unchosen action becomes a fact."""
    review = await review_decision(brain, scope_id, decision)
    if not review.seek:
        return None
    phrases = {
        "autonomy": "сохранить за собой право решать",
        "honesty": "остаться честной",
        "care": "оказать помощь",
        "closeness": "сохранить связь",
    }
    aims = " и ".join(phrases[k] for k in review.seek)
    text = f"В следующий раз, прежде чем отвечать, я проверю, как {aims}."
    return IntentionDraft(text, "review." + review.decision_key, decision.observer_id,
                          decision.partner_id, decision.context_id, review.seek)
