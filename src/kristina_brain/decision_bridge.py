"""An explicit host mapping from one reviewed alternative to one feasible plan.

The host chooses the association. Response probabilities never become value
scores. The delivery carries one extra cue alongside the two existing receipts.
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from .authoring import Row, _before
from .clarification import _observed
from .consequences import ConsequencePreview, Strategy
from .forecast_review import prepare_forecast
from .reading_change import _eligible, _key
from .reflection import Decision, review_decision
from .value_conflicts import Plan, Situation

if TYPE_CHECKING:
    from .engine import BrainEngine

_CUE = "db1."
_FAMILIES = (_CUE, "cf1.", "er1.", "rf1.")


async def _input_matches(
    brain: BrainEngine, scope: str, decision: Decision, source_id: str, sent: Row | None = None,
) -> bool:
    entry = await brain.store.get_memory_entry(scope, source_id)
    return bool(
        entry and _observed(entry, decision.observer_id, decision.partner_id)
        and entry["source"]["revision"] == decision.turn
        and (sent is None or _before(entry["source"], sent))
    )


class DecisionBridge(BaseModel):
    """Persist with the Decision. The digest detects disagreement, not authorship."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    version: Literal["db1"] = "db1"
    alternative_id: str
    selected_index: int
    input_source_id: str | None
    proposal: str
    predicted_response: tuple[float, float, float] | None
    strategy: Strategy
    condition_id: str
    delivery_id: str
    plan: Plan
    grounds: tuple[str, ...]
    forecast_cues: tuple[str, ...]
    seal: str

    def _seal(self, scope_id: str, decision: Decision) -> str:
        fields = self.model_dump_json(exclude={"seal"})
        return _key(scope_id, fields + "\n" + decision.model_dump_json())

    def matches(self, scope_id: str, decision: Decision) -> bool:
        """Check the two host records together, independently of live state."""
        return (
            decision.scope_key == _key(scope_id, "reflection")
            and self.delivery_id == decision.delivery_id and self.plan == decision.plan
            and self.seal == self._seal(scope_id, decision)
        )

    def delivery_cues(self, scope_id: str, decision: Decision) -> list[str]:
        """Attach once to the actual delivery, never to a proposed response."""
        if not self.matches(scope_id, decision):
            raise ValueError("alternative and decision do not match")
        return [*self.forecast_cues, *decision.delivery_cues(scope_id), _CUE + self.seal]

    async def is_recorded(self, brain: BrainEngine, scope_id: str, decision: Decision) -> bool:
        """Verify a unique matching statement. This is no proof of execution or outcome."""
        if not self.matches(scope_id, decision) or not (await brain.profile_for(scope_id)).memory_routing:
            return False
        revision = (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0)
        rows = await brain.store.find_memory_entries(scope_id, [_CUE + self.seal], limit=2)
        if len(rows) != 1 or not _eligible(rows[0], decision.observer_id):
            return False
        sent = rows[0]["source"]
        if sent["revision"] != decision.turn + 1 or sent["delivery_id"] != self.delivery_id:
            return False
        if self.input_source_id is not None and not await _input_matches(
            brain, scope_id, decision, self.input_source_id, sent,
        ):
            return False
        actual = {cue for cue in rows[0]["cues"] if cue.startswith(_FAMILIES)}
        if actual != set(self.delivery_cues(scope_id, decision)):
            return False
        # Stage 13 rechecks the value evidence and any local priority trace.
        # A disputed later outcome does not erase an authenticated delivery.
        review = await review_decision(brain, scope_id, decision)
        if review.status not in ("ok", "unexecuted", "conflict") or review.revision != revision:
            return False
        grounds = await brain.store.find_memory_entries(scope_id, (), source_ids=self.grounds, limit=len(self.grounds))
        return (
            bool(grounds) and len(grounds) == len(self.grounds)
            and all(_eligible(row, decision.observer_id) and _before(row["source"], sent) for row in grounds)
            and revision == (await brain.store.get_expectation_state(scope_id) or {}).get("rev", 0)
            and (await brain.profile_for(scope_id)).memory_routing
        )


async def bind_alternative(
    brain: BrainEngine, scope_id: str, *, view: ConsequencePreview | None, action: str,
    selected_index: int | None, condition_id: str, situation: Situation, plan: Plan | None,
    decision: Decision | None, input_source_id: str | None = None,
) -> DecisionBridge | None:
    """Bind only a complete, current selection. Neither ranking authorizes a fallback."""
    if view is None or decision is None:
        return None
    alternatives = view.alternatives
    if (
        view.status != "ok" or alternatives is None or plan is None or plan != decision.plan
        or type(selected_index) is not int or not 1 <= selected_index < len(view.branches)
        or decision.turn != view.dialogue_revision or decision.revision != alternatives.review.revision
    ):
        return None
    identity = dict(observer_id=decision.observer_id, partner_id=decision.partner_id,
                    context_id=decision.context_id, scene_id=decision.scene_id, action=action)
    if not await view.is_current(brain, scope_id, **identity):
        return None
    branch = view.branches[selected_index]
    if not branch.eligible or branch.index != selected_index:
        return None
    ticket = await prepare_forecast(
        brain, scope_id, **identity, delivery_id=decision.delivery_id,
        selected_index=selected_index, condition_id=condition_id,
    )
    if ticket is None or ticket.strategy != branch.strategy or ticket.predicted != branch.forecast:
        return None
    if input_source_id is not None and not await _input_matches(brain, scope_id, decision, input_source_id):
        return None
    if not await decision.is_current(brain, scope_id, situation):
        return None
    # The ordered action fingerprint covers the original and every generated text.
    review = alternatives.review
    alternative_id = _key(scope_id, json.dumps([
        _CUE, decision.observer_id, decision.partner_id, decision.context_id, decision.scene_id,
        condition_id, decision.turn, decision.revision, review.fingerprint, selected_index, branch.strategy, input_source_id,
    ]))
    grounds = tuple(sorted({s.source_id for g in review.grounds for s in (g.statement, g.experience) if s}))
    forecast = branch.forecast
    link = DecisionBridge(
        alternative_id=alternative_id, selected_index=selected_index, strategy=branch.strategy,
        condition_id=condition_id, delivery_id=decision.delivery_id, plan=plan,
        input_source_id=input_source_id, proposal=alternatives.proposals[selected_index - 1].text,
        predicted_response=(forecast.position, forecast.objection, forecast.other) if forecast else None,
        grounds=grounds, forecast_cues=ticket.cues, seal="",
    )
    return link.model_copy(update={"seal": link._seal(scope_id, decision)})
