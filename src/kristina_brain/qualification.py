"""A scoped exception to a supported rule about initiating calls. No automatic adoption."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal, cast

from .authoring import _before, _values
from .authoring_ru import _clean
from .change_choice import _boundary
from .convictions import _claim, discover_convictions
from .deliberation import _grounds
from .expectations import _validate_ids
from .reading_change import _eligible, _key
from .reflection import Decision, Effects, review_decision
from .self_model import Practice, SelfView, preview_self_model
from .value_conflicts import CLAIMS, VALUES

if TYPE_CHECKING:
    from .engine import BrainEngine

RULE = "близость требует первого звонка с моей стороны"
_TOPIC, _ACT, _LINK, _SEAL = "qn1.t.", "qn1.a.", "qn1.l.", "qn1.s."
_LIMIT = 32
_INDEX = VALUES.index("closeness")
Signal = Literal["question", "support", "mixed", "unknown", "cost", "insufficient"]
Position = Literal["original", "qualified", "retained", "withdrawn"]


def contrast(days: tuple[tuple[bool, Effects], ...]) -> Signal:
    """Compare two voluntary calls to two voluntary pauses, never a forced choice."""
    if len(days) > 4 or any(type(done) is not bool or len(row) != len(VALUES) or any(
        v is not None and (type(v) is not int or v not in (-1, 0, 1)) for v in row
    ) for done, row in days):
        raise ValueError("expected at most four comparable days with four signed effects each")
    if any(None in row for _, row in days):
        return "unknown"
    if any(v == -1 for _, row in days for i, v in enumerate(row) if i != _INDEX):
        return "cost"
    if len(days) != 4 or sum(done for done, _ in days) != 2:
        return "insufficient"
    signs = {(done, row[_INDEX]) for done, row in days}
    if signs == {(True, -1), (False, 1)}:
        return "question"
    if signs == {(True, 1), (False, -1)}:
        return "support"
    return "mixed"


@dataclass(frozen=True, slots=True)
class Episode:
    revision: int
    scene: str
    executed_at: str
    called: bool
    effects: Effects
    sources: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Step:
    position: Position
    source: str
    evidence: tuple[Episode, ...]


def _seal(scope: str, key: str, delivery: str, turn: int, action: str, grounds: tuple[tuple[str, str], ...],
          evidence: tuple[Episode, ...], previous: str) -> str:
    data = [key, delivery, turn, action, grounds, [asdict(e) for e in evidence], previous]
    return _key(scope, json.dumps(data, sort_keys=True))


@dataclass(frozen=True, slots=True)
class Qualification:
    status: str
    revision: int
    turn: int
    binding: str
    condition: str
    grounds: tuple[tuple[str, str], ...] = ()
    steps: tuple[Step, ...] = ()
    evidence: tuple[Episode, ...] = ()
    signal: Signal | None = None
    question: str | None = None

    @property
    def position(self) -> Position | None:
        if self.status != "ok":
            return None
        return self.steps[-1].position if self.steps else "original"

    @property
    def local_rule(self) -> str | None:
        if self.position is None:
            return None
        if self.position == "qualified":
            return f"{self.condition.capitalize()}, я могу не звонить первой и сохранить близость."
        return RULE.capitalize() + "."

    def delivery_cues(self, scope_id: str, *, text: str, delivery_id: str) -> list[str]:
        """Tag only the actual delivered reply after is_current. Questions cannot adopt a rule."""
        _validate_ids(delivery_id=delivery_id)
        line = _clean(text).removesuffix(".")
        condition = self.condition
        if self.question and line == _clean(f"{condition}, я могу не звонить первой и сохранить близость"):
            action = "qualified"
        elif self.question and line == _clean(f"{condition}, я по-прежнему считаю важным звонить первой"):
            action = "retained"
        elif self.position == "qualified" and line == _clean(f"я отменяю исключение для случаев, {condition}"):
            action = "withdrawn"
        else:
            return []
        evidence = self.steps[-1].evidence if action == "withdrawn" else self.evidence
        previous = self.steps[-1].source if self.steps else ""
        seal = _seal(scope_id, self.binding, delivery_id, self.turn, action, self.grounds, evidence, previous)
        return [_TOPIC + self.binding, _ACT + action, _SEAL + seal,
                *(_LINK + str(e.revision) for e in evidence)]

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
        practice: Practice, history: tuple[Decision, ...],
    ) -> bool:
        return self.status == "ok" and self == await preview_qualification(
            brain, scope_id, observer_id=observer_id, partner_id=partner_id,
            context_id=context_id, practice=practice, history=history,
        )


async def _episode(
    brain: BrainEngine, scope: str, d: Decision, practice: Practice, until: datetime,
    before: int, grounds: tuple[str, ...],
) -> Episode | None:
    review = await review_decision(brain, scope, d)
    pair = {practice.doing, practice.skipping}
    if (review.status != "ok" or d.plan not in pair or not pair <= {d.plan, *(p for p, _ in d.alternatives)}
            or not set(grounds) <= set(d.grounds)):
        return None
    execution = await brain.store.get_memory_entry(scope, review.sources[1])
    last = await brain.store.get_memory_entry(scope, review.sources[-1])
    if (not execution or not last or last["source"]["revision"] >= before
            or datetime.fromisoformat(last["source"]["occurred_at"]) > until):
        return None
    when = datetime.fromisoformat(execution["source"]["occurred_at"]).astimezone(UTC)
    return Episode(d.turn + 1, d.scene_id, when.isoformat(), d.plan == practice.doing, review.observed, review.sources)


async def _read(
    brain: BrainEngine, scope: str, observer: str, practice: Practice, history: tuple[Decision, ...],
    model: SelfView, view: Qualification,
) -> Qualification:
    invalid = replace(view, status="unverified")
    report = await discover_convictions(brain, scope, observer_id=observer)
    if report.status != "ok":
        return replace(view, status=report.status)
    key = _claim(scope, RULE)
    item = next((v for v in report.items if key and v.topic == key[0]), None)
    basis = _grounds(item) if item else ()
    if not basis:
        return replace(view, status="no_basis")
    now = brain.clock.now_utc()
    if any(g.statement.occurred_at > now for g in basis):
        return invalid
    grounds = tuple((g.statement.source_id, g.experience.source_id) for g in basis if g.experience)
    # A separate claim about initiating calls must predate every comparison.
    # It is deliberately not one of the four value labels used for ranking.
    value = _claim(scope, CLAIMS[_INDEX])
    anchor = next((v for v in report.items if value and v.topic == value[0]), None)
    backing = _grounds(anchor) if anchor else ()
    if not backing:
        return replace(view, status="no_basis")
    sources = tuple(s.source_id for g in backing for s in (g.statement, g.experience) if s)
    receipts = {d.turn + 1: d for d in history}
    start = basis[-1].statement
    origin = await brain.store.get_memory_entry(scope, start.source_id)
    if not origin:
        return invalid
    first = origin["source"]["revision"]
    rows = await brain.store.find_memory_entries(scope, [_TOPIC + view.binding], limit=_LIMIT + 1)
    if len(rows) > _LIMIT:
        return replace(view, status="incomplete")
    steps: list[Step] = []
    previous = None
    for row in sorted(rows, key=lambda r: r["source"]["revision"]):
        s = row["source"]
        at = datetime.fromisoformat(s["occurred_at"])
        modes, links = _values(row, _ACT), _values(row, _LINK)
        if (not _eligible(row, observer) or _values(row, _TOPIC) != {view.binding}
                or len(modes) != 1 or at > now or (previous and not _before(previous, s))
                or len(links) != 4 or not links <= {str(k) for k in receipts}):
            return invalid
        mode = modes.pop()
        if mode not in ("qualified", "retained", "withdrawn"):
            return invalid
        evidence = []
        for rev in sorted(map(int, links)):
            if rev <= first:
                return invalid
            episode = await _episode(brain, scope, receipts[rev], practice, at, s["revision"], sources)
            if not episode:
                return invalid
            evidence.append(episode)
        saved = tuple(evidence)
        if mode == "withdrawn":
            if not steps or steps[-1].position != "qualified" or saved != steps[-1].evidence:
                return invalid
        elif (steps or len({e.scene for e in saved}) != 4 or len({e.executed_at[:10] for e in saved}) != 4
              or any(datetime.fromisoformat(e.executed_at) <= at - timedelta(days=30) for e in saved)
              or contrast(tuple((e.called, e.effects) for e in saved)) != "question"):
            return invalid
        seal = _seal(scope, view.binding, s["delivery_id"], s["revision"] - 1, mode, grounds,
                     saved, previous["source_id"] if previous else "")
        if _values(row, _SEAL) != {seal}:
            return invalid
        steps.append(Step(cast(Position, mode), s["source_id"], saved))
        previous = s
    view = replace(view, grounds=grounds, steps=tuple(steps))
    if steps:
        return view
    boundary, _ = await _boundary(brain, scope, observer, model.binding)
    if boundary != "open":
        return replace(view, status="closed" if boundary == "close" else boundary)
    if model.desired is not None:
        return replace(view, status="explicit_choice")
    current = []
    for act in model.evidence:
        if act.choice_revision <= first:
            continue
        decision = receipts[act.choice_revision]
        choice = await brain.store.get_memory_entry(scope, act.choice)
        if not choice or datetime.fromisoformat(choice["source"]["occurred_at"]) < start.occurred_at:
            return invalid
        episode = await _episode(brain, scope, decision, practice, now, model.turn + 1, sources)
        if not episode or episode.sources[:2] != (act.choice, act.execution):
            return invalid
        current.append(episode)
    signal = contrast(tuple((e.called, e.effects) for e in current))
    question = f"Обязательно ли мне звонить первой, {practice.condition}?" if signal == "question" else None
    return replace(view, evidence=tuple(current), signal=signal, question=question)


async def preview_qualification(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    practice: Practice, history: tuple[Decision, ...],
) -> Qualification:
    """Read a conditional exception only in the same relationship and context."""
    if (practice.present, practice.infinitive) != ("звоню первой", "звонить первой"):
        raise ValueError("this pilot only reviews initiating a call")
    model = await preview_self_model(brain, scope_id, observer_id=observer_id, partner_id=partner_id,
                                     context_id=context_id, practice=practice, history=history)
    view = Qualification(model.status, model.revision, model.turn, model.binding, practice.condition)
    if model.status != "ok":
        return view
    result = await _read(brain, scope_id, observer_id, practice, history, model, view)
    if not await model.is_current(brain, scope_id, observer_id=observer_id, partner_id=partner_id,
                                  context_id=context_id, practice=practice, history=history):
        return replace(view, status="stale")
    return result
