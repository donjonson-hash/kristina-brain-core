"""Два отображения ключей состояния на облегчение и затрату — сравнение.

Старое (`experienced_value.measure_effect`) НЕ меняется. Здесь добавляется новое,
охватывающее все семь ключей ядра, и обе применяются к одним и тем же событиям.

Объявленное правило разработчика: выбор «хорошей стороны» для каждого ключа.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .experienced_value import measure_effect

VERSION = "full-relief-mapping.v1"

# Объявлено в предрегистрации §2.
GOOD_UP = ("happiness", "curiosity", "creativity")          # рост — облегчение
GOOD_DOWN = ("loneliness", "anxiety", "irritation")        # снижение — облегчение
RESOURCE = ("energy",)                                     # падение — затрата


def measure_effect_full(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Отображение, охватывающее все семь ключей состояния ядра."""
    def g(state: Mapping[str, Any], key: str) -> float:
        return float(state.get(key, 0.5))

    relief_parts = {}
    for k in GOOD_UP:
        relief_parts[f"{k}_up"] = round(g(after, k) ** 2 - g(before, k) ** 2, 8)
    for k in GOOD_DOWN:
        relief_parts[f"{k}_down"] = round(g(before, k) ** 2 - g(after, k) ** 2, 8)
    cost_parts = {f"{k}_down": round((1 - g(after, k)) ** 2 - (1 - g(before, k)) ** 2, 8)
                  for k in RESOURCE}
    relief = round(sum(relief_parts.values()), 8)
    cost = round(sum(cost_parts.values()), 8)
    return {
        "mapping": "full-seven-keys",
        "relief_parts": relief_parts, "cost_parts": cost_parts,
        "relief": relief, "cost": cost, "value": round(relief - cost, 8),
        "good_up": list(GOOD_UP), "good_down": list(GOOD_DOWN), "resource": list(RESOURCE),
        "formula": "relief - cost, все семь ключей ядра",
    }


def compare_mappings(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Оба отображения на одной и той же паре состояний."""
    old = measure_effect(before, after)
    new = measure_effect_full(before, after)
    return {
        "old_mapping": {"relief": old["relief"], "cost": old["cost"], "value": old["value"],
                        "keys_used": list(old.get("formula", "")) and "happiness, irritation, anxiety, energy"},
        "new_mapping": {"relief": new["relief"], "cost": new["cost"], "value": new["value"],
                        "relief_parts": new["relief_parts"], "cost_parts": new["cost_parts"]},
        "value_changed": old["value"] != new["value"],
        "old_value": old["value"], "new_value": new["value"],
    }
