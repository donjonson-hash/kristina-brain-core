"""Эффект попытки из собственных механизмов реакции ядра.

Заменяет рукописные словари дельт конфигурации ветви на механизм ядра:
`emotions.REACTION_DELTAS` — закрытый словарь сдвигов семи параметров состояния,
применяемый с объявленной интенсивностью. Тот же механизм уже используется в
`unfinished_business.apply_reaction`.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .emotions import FAST_STATE_KEYS, REACTION_DELTAS
from .experienced_value import measure_effect

VERSION = "reaction-driven-effect.v1"

# Объявленные сценарии реакций. Имена и интенсивности — объявлены в предрегистрации;
# величина сдвига состояния берётся из таблицы ядра, а не отсюда.
SCENARIOS = {
    "RD_A": {"reaction": "warmth", "intensity": 0.8},
    "RD_B": {"reaction": "neutral", "intensity": 0.1},
    "RD_C": {"reaction": "warmth", "intensity": 0.8},
}


def apply_core_reaction(fast_state: Mapping[str, Any], reaction: str, intensity: float) -> dict[str, Any]:
    """Применяет REACTION_DELTAS ядра к состоянию — тот же механизм, что в unfinished_business."""
    deltas = REACTION_DELTAS.get(reaction, REACTION_DELTAS["neutral"])
    out = {k: float(fast_state.get(k, 0.5)) for k in FAST_STATE_KEYS}
    for key in FAST_STATE_KEYS:
        out[key] = max(0.0, min(1.0, out[key] + float(intensity) * float(deltas.get(key, 0.0))))
    return out


def effect_from_core_reaction(before: Mapping[str, Any], reaction: str, intensity: float) -> dict[str, Any]:
    """Эффект попытки: состояние меняется механизмом ядра, затем измеряется формулой _balance."""
    after = apply_core_reaction(before, reaction, intensity)
    effect = measure_effect(before, after)
    effect["reaction"] = reaction
    effect["intensity"] = float(intensity)
    effect["delta_source"] = "emotions.REACTION_DELTAS"
    effect["deltas_applied"] = {k: REACTION_DELTAS.get(reaction, {}).get(k, 0.0) for k in FAST_STATE_KEYS}
    return effect
