"""Observations of contact and the automatic sleep clock.

A receipt opens one observation window. A reply and the expiry of the window
are facts about scheduling only. Neither supplies a training sample. The
bounded synapse update below is still available for explicitly scored tasks.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# Plastic synapses of the proactive-outreach pathway and their factory weights.
OUTREACH_PATH_SYNAPSES: tuple[str, ...] = (
    "sensor_warmth->inter_rapport_drive",
    "sensor_silence_window->inter_rapport_drive",
    "inter_rapport_drive->gate_proactive_outreach",
)
# Relative weight change -> desire multiplier gain (before the profile's clamp).
AFFINITY_GAIN = 2.5
MAX_RECENT_OUTCOMES = 10


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def outreach_multiplier(
    weights: Mapping[str, float],
    defaults: Mapping[str, float],
    max_shift: float,
) -> float:
    """Diagnostic for explicitly trained weights. Never used to select outreach.

    Returns exactly 1.0 for factory weights, so an untrained agent decides as before.
    """
    rel: list[float] = []
    for key in OUTREACH_PATH_SYNAPSES:
        base = defaults.get(key)
        cur = weights.get(key)
        if base is None or cur is None or abs(base) < 1e-9:
            continue
        rel.append((float(cur) - float(base)) / abs(float(base)))
    if not rel:
        return 1.0
    affinity = sum(rel) / len(rel)
    bound = abs(float(max_shift))
    return round(1.0 + _clamp(affinity * AFFINITY_GAIN, -bound, bound), 4)


def outreach_weight_step(weight: float, base: float, drive: float, max_shift: float) -> float:
    """New weight of an outreach synapse after a night with ``drive`` = plasticity * reward * trace * gain.

    The step does not shrink as the weight grows, so forgetting is as fast as learning.
    The weight stays where ``outreach_multiplier`` can still show the change.
    """
    band = abs(float(max_shift)) / AFFINITY_GAIN
    moved = weight + drive * (1.0 - abs(base))
    return _clamp(_clamp(moved, base * (1.0 - band), base * (1.0 + band)), -1.0, 1.0)


@dataclass
class LearningState:
    """Per-scope learning bookkeeping, stored with a CAS revision."""

    evaluated_proactive_at: str | None = None
    last_auto_sleep_at: str | None = None
    recent_outcomes: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> LearningState:
        raw = raw or {}
        recent = raw.get("recent_outcomes")
        return cls(
            evaluated_proactive_at=raw.get("evaluated_proactive_at"),
            # Old queued scores were derived solely from replies and timeouts.
            # Retain the audit trail and last sleep, never revive those scores.
            last_auto_sleep_at=raw.get("last_auto_sleep_at"),
            recent_outcomes=list(recent) if isinstance(recent, list) else [],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluated_proactive_at": self.evaluated_proactive_at,
            "reward_sum": 0.0,
            "reward_count": 0,
            "last_auto_sleep_at": self.last_auto_sleep_at,
            "recent_outcomes": self.recent_outcomes[-MAX_RECENT_OUTCOMES:],
        }

    def record(self, proactive_at: datetime, outcome: str, at: datetime) -> None:
        self.evaluated_proactive_at = proactive_at.isoformat()
        self.recent_outcomes.append(
            {"proactive_at": proactive_at.isoformat(), "outcome": outcome, "reward": 0.0, "at": at.isoformat()}
        )
        self.recent_outcomes = self.recent_outcomes[-MAX_RECENT_OUTCOMES:]
