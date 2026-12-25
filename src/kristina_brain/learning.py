"""Closed-loop self-learning: outcome rewards for proactive outreach (v1.8.0).

The engine already has the learning machinery (three-factor Hebbian rule in sleep,
nightly drift of mode baselines, Bayesian trust of priors), but nothing fed it:
reward came only from callers of /v1/sleep and sleep never ran on its own. This
module closes the loop, behind ``PersonaProfile.adaptive_learning`` (off by default):

1. **Outcome reward.** After a confirmed proactive delivery, the first user reply within
   ``learning_reply_window_hours`` yields a reward from its tone and latency
   (fast warm reply -> positive, irritated reply -> negative); no reply within the
   window counts as ``IGNORED_REWARD``. Only the latest delivery is eligible, at most once.
2. **Credit assignment.** Confirming a proactive delivery pulses the outreach pathway
   (silence -> rapport drive -> outreach gate), so the eligibility traces that the
   sleep rule multiplies by the reward sit exactly on the synapses that caused it.
3. **Automatic sleep.** A heartbeat during the agent's quiet hours runs consolidation
   at most once per ``learning_auto_sleep_interval_hours`` with the mean reward
   collected since the previous sleep (claimed atomically across workers).
4. **Learned synapses steer the decision.** The relative change of the plastic
   outreach-path weights scales the talk/share/ask desires by at most
   ``±learning_max_outreach_shift``. Untrained weights give exactly 1.0, so
   decisions are unchanged until the agent has actually learned something.
5. **Forgetting.** A trained weight stops where the shift reaches its limit and moves
   down as easily as up. Otherwise it keeps growing unseen, and a person who falls
   silent changes nothing for weeks (``outreach_weight_step``).

Everything here is deterministic and LLM-free.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# Tone of the reply -> valence. "neutral" is mildly positive: the user did answer.
REACTION_VALENCE: Mapping[str, float] = {
    "warmth": 1.0,
    "curiosity": 0.6,
    "neutral": 0.2,
    "concern": -0.3,
    "frustration": -1.0,
}
IGNORED_REWARD = -0.4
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


def reply_reward(reaction: str, intensity: float, latency_hours: float, window_hours: float) -> float:
    """Reward in [-1, 1] for a user reply that followed a proactive message."""
    valence = REACTION_VALENCE.get(reaction, 0.0)
    strength = 0.5 + 0.5 * _clamp(float(intensity), 0.0, 1.0)
    if valence < 0.0:
        # An irritated reply is a negative outcome however fast it came.
        return round(_clamp(valence * strength, -1.0, 1.0), 4)
    timeliness = _clamp(1.0 - float(latency_hours) / max(float(window_hours), 1e-6), 0.0, 1.0)
    return round(_clamp(valence * strength * (0.5 + 0.5 * timeliness), -1.0, 1.0), 4)


def outreach_multiplier(
    weights: Mapping[str, float],
    defaults: Mapping[str, float],
    max_shift: float,
) -> float:
    """Desire multiplier from how far the outreach pathway has been trained.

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
    reward_sum: float = 0.0
    reward_count: int = 0
    last_auto_sleep_at: str | None = None
    recent_outcomes: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> LearningState:
        raw = raw or {}
        recent = raw.get("recent_outcomes")
        return cls(
            evaluated_proactive_at=raw.get("evaluated_proactive_at"),
            reward_sum=float(raw.get("reward_sum", 0.0)),
            reward_count=int(raw.get("reward_count", 0)),
            last_auto_sleep_at=raw.get("last_auto_sleep_at"),
            recent_outcomes=list(recent) if isinstance(recent, list) else [],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluated_proactive_at": self.evaluated_proactive_at,
            "reward_sum": round(self.reward_sum, 6),
            "reward_count": self.reward_count,
            "last_auto_sleep_at": self.last_auto_sleep_at,
            "recent_outcomes": self.recent_outcomes[-MAX_RECENT_OUTCOMES:],
        }

    @property
    def mean_reward(self) -> float:
        return round(self.reward_sum / self.reward_count, 4) if self.reward_count else 0.0

    def record(self, proactive_at: datetime, outcome: str, reward: float, at: datetime) -> None:
        self.evaluated_proactive_at = proactive_at.isoformat()
        self.reward_sum += reward
        self.reward_count += 1
        self.recent_outcomes.append(
            {"proactive_at": proactive_at.isoformat(), "outcome": outcome, "reward": reward, "at": at.isoformat()}
        )
        self.recent_outcomes = self.recent_outcomes[-MAX_RECENT_OUTCOMES:]
