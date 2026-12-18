"""Verify a pre-delivery forecast against the observed response, without changing memory."""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import astuple, dataclass, field
from typing import TYPE_CHECKING, Literal, cast

from .authoring import _values
from .consequences import (
    _LIMIT,
    Evidence,
    Probabilities,
    Row,
    Strategy,
    _group,
    _model,
    _pairs,
    _predict,
    consequence_cues,
    preview_consequences,
)
from .expectations import _validate_ids
from .forecast_diagnostics import Diagnosis, Step, _loss, diagnose
from .reading_change import _key

if TYPE_CHECKING:
    from .engine import BrainEngine

_CONDITION = "er1.c."
_SCENE = "er1.s."
_SEAL = "er1.f."


@dataclass(frozen=True, slots=True)
class ForecastTicket:
    strategy: Strategy
    predicted: Probabilities | None
    cues: tuple[str, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class ForecastReview:
    status: Literal["ok", "disabled", "incomplete", "unverified", "stale"]
    strategy: Strategy | None = None
    prediction: Probabilities | None = None
    loss: float | None = None
    diagnosis: Diagnosis | None = None
    evidence: tuple[Evidence, ...] = field(default=(), repr=False)
    verified_span: int = 0
    revision: int = 0
    binding: str = field(default="", repr=False)

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str,
        context_id: str, scene_id: str, delivery_id: str,
    ) -> bool:
        return self.status == "ok" and self == await review_forecast(
            brain, scope_id, observer_id=observer_id, partner_id=partner_id, context_id=context_id,
            scene_id=scene_id, delivery_id=delivery_id,
        )


def _seal(
    scope: str, group: str, receipt: str, strategy: str, revision: int, scene: str, condition: str,
    predicted: Probabilities | None, prefix: list[Evidence] | tuple[Evidence, ...],
) -> str:
    # This digest detects disagreement with the host's pre-turn data. It is not a signature.
    values = [round(p, 12) for p in astuple(predicted)] if predicted else None
    payload = [group, receipt, strategy, revision, scene, condition, values,
               [[e.reply_source_id, e.response_source_id, e.response] for e in prefix]]
    return _key(scope, json.dumps(payload, separators=(",", ":")))


async def prepare_forecast(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    scene_id: str, action: str, selected_index: int, delivery_id: str, condition_id: str,
) -> ForecastTicket | None:
    """Call before dispatch for the single selected eligible plan. The host owns delivery."""
    _validate_ids(condition_id=condition_id, delivery_id=delivery_id)
    if type(selected_index) is not int or selected_index < 1:
        raise ValueError("select one eligible alternative")
    view = await preview_consequences(
        brain, scope_id, observer_id=observer_id, partner_id=partner_id, context_id=context_id,
        scene_id=scene_id, action=action,
    )
    if view.status != "ok":
        return None
    if selected_index >= len(view.branches) or not view.branches[selected_index].eligible:
        raise ValueError("unknown or ineligible alternative")
    branch = view.branches[selected_index]
    cues = consequence_cues(
        scope_id, observer_id=observer_id, partner_id=partner_id, context_id=context_id,
        delivery_id=delivery_id, label=branch.strategy,
    )
    scene, condition = _key(scope_id, scene_id), _key(scope_id, condition_id)
    group = _group(scope_id, observer_id, partner_id, context_id)
    seal = _seal(scope_id, group, delivery_id, branch.strategy, view.dialogue_revision,
                 scene, condition, branch.forecast, branch.evidence)
    cues.extend((_CONDITION + condition, _SCENE + scene, _SEAL + seal))
    return ForecastTicket(branch.strategy, branch.forecast, tuple(cues))


def _reviews(
    rows: list[Row], scope: str, group: str, observer: str, partner: str, revision: int,
    *, receipt: str | None = None, wanted: set[str] | None = None,
) -> Iterator[tuple[str, str, ForecastReview]]:
    """Replay once per strategy, yielding sealed prefixes for the requested observations."""
    sources = {row["source"]["source_id"]: row for row in rows}
    for strategy, pairs in _pairs(rows, scope, group, observer, partner).items():
        if strategy == "override":
            continue
        if receipt is not None and not any(
            sources[p.reply_source_id]["source"]["delivery_id"] == receipt for p in pairs
        ):
            continue
        model = _model()
        steps = []
        for i, pair in enumerate(pairs):
            row = sources[pair.reply_source_id]
            source = row["source"]
            predicted = _predict(model, i)
            conditions, scenes = _values(row, _CONDITION), _values(row, _SCENE)
            condition = next(iter(conditions)) if len(conditions) == 1 else ""
            scene_key = next(iter(scenes)) if len(scenes) == 1 else ""
            seal = _seal(scope, group, source["delivery_id"], strategy, source["revision"] - 1,
                         scene_key, condition, predicted, pairs[:i])
            verified = bool(scene_key and condition and _values(row, _SEAL) == {seal})
            if verified:
                steps.append(Step(condition, pair.response, predicted))
            else:
                # Legacy observations inform the old predictor but cannot be scored as prior forecasts.
                steps.clear()
            if (verified and (receipt is None or source["delivery_id"] == receipt)
                    and (wanted is None or pair.response_source_id in wanted)):
                yield scene_key, condition, ForecastReview(
                    "ok", cast(Strategy, strategy), predicted, _loss(predicted, pair.response) if predicted else None,
                    diagnose(tuple(steps)), tuple(pairs[:i + 1]), len(steps), revision, seal,
                )
            model.observe("partner", pair.response)


async def review_forecast(
    brain: BrainEngine, scope_id: str, *, observer_id: str, partner_id: str, context_id: str,
    scene_id: str, delivery_id: str,
) -> ForecastReview:
    """Locate a receipt, verify the prefix and stop at its first observed answer."""
    group = _group(scope_id, observer_id, partner_id, context_id)
    _validate_ids(scene_id=scene_id, delivery_id=delivery_id)
    if not (await brain.profile_for(scope_id)).memory_routing:
        return ForecastReview("disabled")
    revision = int((await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0))
    rows = await brain.store.find_memory_entries(scope_id, [group], limit=_LIMIT + 1)
    if len(rows) > _LIMIT:
        return ForecastReview("incomplete")
    reviews = _reviews(rows, scope_id, group, observer_id, partner_id, revision, receipt=delivery_id)
    result = next((view for scene, _, view in reviews if scene == _key(scope_id, scene_id)),
                  ForecastReview("unverified"))
    if (revision != (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0)
            or not (await brain.profile_for(scope_id)).memory_routing):
        return ForecastReview("stale")
    return result
