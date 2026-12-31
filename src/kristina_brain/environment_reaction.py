"""Реакция возникает из поведения среды, а не задаётся сценарием.

Цепочка: наблюдаемые свойства события среды -> AppraisalVector ядра ->
`perception.map_appraisal_to_reaction` (объявленное правило ядра) -> реакция и
интенсивность -> `emotions.REACTION_DELTAS` -> сдвиг состояния -> формула `_balance`.

Реакция и интенсивность сценарием НЕ задаются.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .emotions import FAST_STATE_KEYS, REACTION_DELTAS
from .experienced_value import measure_effect
from .perception import AppraisalVector, map_appraisal_to_reaction

VERSION = "environment-reaction.v1"


@dataclass(frozen=True)
class EnvironmentEvent:
    """Наблюдаемые свойства того, что сделала среда. Это описание действия среды."""
    name: str
    novelty: float = 0.0
    relevance: float = 0.0
    valence_hint: float = 0.0
    intensity: float = 0.0
    norm_fit: float = 0.0
    controllability: float = 0.5
    certainty: float = 0.5

    def appraisal(self) -> AppraisalVector:
        return AppraisalVector(
            novelty=self.novelty, relevance=self.relevance,
            controllability=self.controllability, certainty=self.certainty,
            norm_fit=self.norm_fit, valence_hint=self.valence_hint, intensity=self.intensity,
        ).normalized()

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "novelty": self.novelty, "relevance": self.relevance,
                "valence_hint": self.valence_hint, "intensity": self.intensity,
                "norm_fit": self.norm_fit, "controllability": self.controllability,
                "certainty": self.certainty}


def apply_core_reaction(fast_state: Mapping[str, Any], reaction: str, intensity: float) -> dict[str, Any]:
    deltas = REACTION_DELTAS.get(reaction, REACTION_DELTAS["neutral"])
    out = {k: float(fast_state.get(k, 0.5)) for k in FAST_STATE_KEYS}
    for key in FAST_STATE_KEYS:
        out[key] = max(0.0, min(1.0, out[key] + float(intensity) * float(deltas.get(key, 0.0))))
    return out


def react_to_event(fast_state: Mapping[str, Any], event: EnvironmentEvent) -> dict[str, Any]:
    """Полная цепочка: событие среды -> реакция по правилу ядра -> сдвиг -> эффект."""
    ap = event.appraisal()
    verdict = map_appraisal_to_reaction(ap)          # правило ядра
    reaction = verdict["reaction"]
    intensity = float(verdict["intensity"])
    after = apply_core_reaction(fast_state, reaction, intensity)
    effect = measure_effect(fast_state, after)
    return {
        "event": event.to_dict(),
        "reaction_from_core_rule": reaction,
        "intensity_from_core_rule": intensity,
        "rule_reason": verdict["reason"],
        "rule_version": "reaction-map.v1",
        "deltas_in_core_table": {k: REACTION_DELTAS.get(reaction, {}).get(k, 0.0) for k in FAST_STATE_KEYS},
        "deltas_actually_applied": {k: round(intensity * float(REACTION_DELTAS.get(reaction, {}).get(k, 0.0)), 8)
                                     for k in FAST_STATE_KEYS},
        "effect": effect,
        "state_after": {k: round(v, 6) for k, v in after.items()},
    }
