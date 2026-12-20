"""Opt-in generation from one proposed act. No host-supplied fallback or execution."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from .alternatives_ru import Proposal, draft
from .deliberation import ChoicePreview, preview_choice

if TYPE_CHECKING:
    from .engine import BrainEngine


@dataclass(frozen=True, slots=True)
class AlternativePreview:
    """The review covers the original action at index 0 followed by generated plans."""

    review: ChoicePreview
    proposals: tuple[Proposal, ...] = field(default=(), repr=False)

    @property
    def suggested(self) -> Proposal | None:
        index = self.review.recommended
        if self.review.outcome == "switch" and index is not None and 1 <= index <= len(self.proposals):
            return self.proposals[index - 1]
        return None

    async def is_current(
        self, brain: BrainEngine, scope_id: str, *, observer_id: str, scene_id: str, action: str,
    ) -> bool:
        """Recompute from the single original input, including the actual generated text."""
        if self.review.status != "ok" or (scope_id, observer_id, scene_id) != (
            self.review.scope_id, self.review.observer_id, self.review.scene_id,
        ):
            return False
        return self == await preview_alternatives(
            brain, scope_id, observer_id=observer_id, scene_id=scene_id, action=action,
        )


async def preview_alternatives(
    brain: BrainEngine, scope_id: str, *, observer_id: str, scene_id: str, action: str,
) -> AlternativePreview:
    """Draft only on a grounded conflict. Check all drafts against the same live position."""
    original = await preview_choice(
        brain, scope_id, observer_id=observer_id, scene_id=scene_id, actions=(action,),
    )
    if original.status != "ok" or original.outcome != "defer" or original.effects != ("conflict",):
        return AlternativePreview(original)
    proposals = draft(action)
    if not proposals:
        return AlternativePreview(original)
    review = await preview_choice(
        brain, scope_id, observer_id=observer_id, scene_id=scene_id,
        actions=(action, *(p.text for p in proposals)),
    )
    if (review.status != "ok" or review.revision != original.revision or review.grounds != original.grounds
            or review.effects != ("conflict", *("aligned" for _ in proposals))
            or review.outcome != "switch" or review.recommended != 1):
        return AlternativePreview(replace(original, status="stale", outcome="abstain", effects=(), grounds=()))
    return AlternativePreview(review, proposals)
