"""Shared decoding of incoming events for the HTTP and MCP adapters."""
from __future__ import annotations

from typing import Annotated, Self

from pydantic import BaseModel, Field, model_validator

from .appraisal import Appraisal, InterestAction, Reaction

Intensity = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
NonBlank = Annotated[str, Field(pattern=r"\S")]


class IngestEvent(BaseModel):
    scope_id: NonBlank
    event_id: NonBlank
    user_input: NonBlank
    reaction: Reaction | None = Field(
        default=None,
        description="Omit or use null for engine appraisal. Explicit neutral bypasses the model.",
    )
    intensity: Intensity
    source_quote: str | None = Field(default=None, max_length=300)
    topic: str | None = Field(default=None, max_length=120)
    reflection: str | None = Field(default=None, max_length=300)
    interest_action: InterestAction | None = None
    detected_location: str | None = None
    detected_timezone: str | None = None
    environment_cue: str | None = None

    @model_validator(mode="after")
    def _appraisal_needs_reaction(self) -> Self:
        # Older MCP clients may supply intensity and an empty reflection from
        # the advertised schema even when the caller supplied no appraisal.
        extra = (self.source_quote, self.topic, self.reflection or None, self.interest_action)
        if self.reaction is None and any(v is not None for v in extra):
            raise ValueError("source_quote, topic, reflection and interest_action require reaction")
        return self

    def explicit_appraisal(self, *, user_input: str, default_topic: str) -> Appraisal | None:
        """Leave automatic assessment, fallback and duplicate handling to the engine."""
        if self.reaction is None:
            return None
        return Appraisal(
            reaction=self.reaction,
            intensity=self.intensity,
            source_quote=(self.source_quote or "").strip() or user_input[:100],
            interest_action=self.interest_action or "keep",
            topic=(self.topic or "").strip() or default_topic,
            reflection=(self.reflection or "").strip(),
            detected_location=self.detected_location,
            detected_timezone=self.detected_timezone,
            environment_cue=self.environment_cue,
        )
