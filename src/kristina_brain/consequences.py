"""Read-only, one-response forecasts for the original plan and its alternatives."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt
from typing import TYPE_CHECKING, Any, Literal, cast

from .alternatives import AlternativePreview, preview_alternatives
from .authoring import _before, _values
from .expectations import _validate_ids
from .forecast import PlayerForecaster
from .reading_change import _eligible, _key
from .routing import active_zones

if TYPE_CHECKING:
    from .engine import BrainEngine

Strategy = Literal["override", "ask_preference", "return_choice", "ask_permission"]
Response = Literal["position", "objection", "other"]
Status = Literal["ok", "not_applicable", "disabled", "no_basis", "incomplete", "stale"]
_STRATEGIES = ("override", "ask_preference", "return_choice", "ask_permission")
_RESPONSES = ("position", "objection", "other")
_LIMIT = 512
_MIN_PAIRS = 8
_WINDOW = 30  # Roughly the total discounted count at the fast 20-decision half-life.
_GROUP = "cf1.g."
_LINK = "cf1.d."
_TAG = "cf1.t."
Row = dict[str, Any]


def _group(scope_id: str, observer_id: str, partner_id: str, context_id: str) -> str:
    _validate_ids(observer_id=observer_id, partner_id=partner_id, context_id=context_id)
    if observer_id == partner_id or not isinstance(scope_id, str) or not scope_id.strip():
        raise ValueError("require a scope and distinct participants")
    return _GROUP + _key(scope_id, "/".join((observer_id, partner_id, context_id)))


def consequence_cues(
    scope_id: str, *, observer_id: str, partner_id: str, context_id: str, delivery_id: str,
    label: Strategy | Response,
) -> list[str]:
    """Trusted host labels one delivered strategy and separately its next observed response."""
    _validate_ids(delivery_id=delivery_id)
    if label not in (*_STRATEGIES, *_RESPONSES):
        raise ValueError("unrecognized consequence label")
    return [
        _group(scope_id, observer_id, partner_id, context_id),
        _LINK + _key(scope_id, delivery_id), _TAG + label,
    ]


@dataclass(frozen=True, slots=True)
class Evidence:
    reply_source_id: str
    response_source_id: str
    response: Response


@dataclass(frozen=True, slots=True)
class Probabilities:
    position: float
    objection: float
    other: float


@dataclass(frozen=True, slots=True)
class Branch:
    index: int
    strategy: Strategy
    eligible: bool
    evidence: tuple[Evidence, ...] = field(repr=False)
    forecast: Probabilities | None


@dataclass(frozen=True, slots=True)
class ConsequencePreview:
    status: Status
    dialogue_revision: int
    partner_id: str
    context_id: str
    alternatives: AlternativePreview | None = None
    branches: tuple[Branch, ...] = ()
    preferred_index: int | None = None

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
        scene_id: str, action: str,
    ) -> bool:
        if self.status != "ok" or (partner_id, context_id) != (self.partner_id, self.context_id):
            return False
        return self == await preview_consequences(
            brain, scope_id, observer_id=observer_id, partner_id=partner_id, context_id=context_id,
            scene_id=scene_id, action=action,
        )


def _model() -> PlayerForecaster:
    # One isolated model per strategy. The forecaster's population is never shared.
    return PlayerForecaster(_RESPONSES, order=1, use_features=False)


def _predict(model: PlayerForecaster, n: int) -> Probabilities | None:
    if n < _MIN_PAIRS:
        return None
    raw = model.predict("partner").probabilities
    # Shrink short series toward a uniform distribution with one count per class.
    return Probabilities(*((n * raw[k] + 1) / (n + len(_RESPONSES)) for k in _RESPONSES))


def _branch(index: int, strategy: Strategy, evidence: tuple[Evidence, ...]) -> Branch:
    model = _model()
    for pair in evidence:
        model.observe("partner", pair.response)
    return Branch(index, strategy, index > 0, evidence, _predict(model, len(evidence)))


def _prefer(candidates: list[tuple[int, Probabilities | None, int]]) -> int | None:
    """Compare eligible plans only. The small-sample buffer is a heuristic, not a confidence interval."""
    if len(candidates) < 2 or any(p is None or n < _MIN_PAIRS for _, p, n in candidates):
        return None
    for index, p, n in candidates:
        if p and all(
            q is not None and p.position - q.position >= 0.82 * sqrt(1 / min(_WINDOW, n) + 1 / min(_WINDOW, m))
            and p.objection <= q.objection
            for j, q, m in candidates if j != index
        ):
            return index
    return None


def _pairs(
    rows: list[Row], scope: str, group: str, observer: str, partner: str,
) -> dict[str, list[Evidence]]:
    """Join one receipt to the immediately following response. Reject ambiguous labels."""
    by_revision = {row["source"]["revision"]: row for row in rows}
    result: dict[str, list[Evidence]] = {}
    for rev, row in sorted(by_revision.items()):
        source = row["source"]
        answer = by_revision.get(rev + 1)
        if not answer or not _eligible(row, observer):
            continue
        other = answer["source"]
        if (other["channel"] != "observation" or other["kind"] not in ("observed", "confirmed")
                or other["observer_id"] != observer or other["author_id"] != partner
                or not _before(source, other)):
            continue
        required = {"associative", "semantic", "episodic"}
        last = {note["zone"]: note for note in answer["interpretations"]}
        if not required.issubset(active_zones(answer)) or any(
            last[z].get("router_version") != 1 or last[z]["source_revision"] != other["revision"]
            for z in required
        ):
            continue
        receipt = _key(scope, source["delivery_id"])
        if any(_values(entry, _LINK) != {receipt} or _values(entry, _GROUP) != {group[len(_GROUP):]}
               for entry in (row, answer)):
            continue
        actions, outcomes = _values(row, _TAG), _values(answer, _TAG)
        if len(actions) != 1 or len(outcomes) != 1:
            continue
        strategy, observed = actions.pop(), outcomes.pop()
        if strategy in _STRATEGIES and observed in _RESPONSES:
            result.setdefault(strategy, []).append(
                Evidence(source["source_id"], other["source_id"], cast(Response, observed))
            )
    return result


async def preview_consequences(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    scene_id: str, action: str,
) -> ConsequencePreview:
    """Inspect one decision without recording a prediction, training live models or taking action."""
    group = _group(scope_id, observer_id, partner_id, context_id)
    dialogue = await brain.store.get_dialogue_state(scope_id) or {}
    identity = (int(dialogue.get("revision", 0)), partner_id, context_id)
    view = await preview_alternatives(brain, scope_id, observer_id=observer_id, scene_id=scene_id, action=action)
    if view.review.status != "ok":
        return ConsequencePreview(view.review.status, *identity)
    if not view.proposals:
        return ConsequencePreview("not_applicable", *identity)
    rows = await brain.store.find_memory_entries(scope_id, [group], limit=_LIMIT + 1)
    if len(rows) > _LIMIT:
        return ConsequencePreview("incomplete", *identity)
    history = _pairs(rows, scope_id, group, observer_id, partner_id)
    strategies: tuple[Strategy, ...] = ("override", *(p.strategy for p in view.proposals))
    branches = tuple(_branch(i, k, tuple(history.get(k, ()))) for i, k in enumerate(strategies))
    if not await view.is_current(brain, scope_id, observer_id=observer_id, scene_id=scene_id, action=action):
        return ConsequencePreview("stale", *identity)
    latest = await brain.store.get_dialogue_state(scope_id) or {}
    if latest.get("revision", 0) != identity[0]:
        return ConsequencePreview("stale", *identity)
    allowed = [(b.index, b.forecast, len(b.evidence)) for b in branches if b.eligible]
    return ConsequencePreview("ok", *identity, view, branches, _prefer(allowed))
