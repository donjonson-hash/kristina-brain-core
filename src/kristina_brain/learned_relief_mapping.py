"""Отображение ключей состояния на облегчение, выводимое ядром из его опыта.

Критерий «стало лучше» берётся из семантики ядра: потребность закрылась подтверждением
компетенции (правило ядра, а не моя оценка). Ядро ведёт историю пар «сдвиг состояния ->
потребность закрылась или нет» и для каждого из семи ключей выводит, какой знак сдвига
сопровождается закрытием потребности чаще.

Объявленные инженерные константы: MIN_OBSERVATIONS и MIN_DIFFERENCE.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .emotions import FAST_STATE_KEYS

VERSION = "learned-relief.v1"

MIN_OBSERVATIONS = 4
MIN_DIFFERENCE = 0.25


class ReliefLearner:
    """Выводит, какие сдвиги состояния для этого ядра являются облегчением."""

    def __init__(self, *, min_observations: int = MIN_OBSERVATIONS,
                 min_difference: float = MIN_DIFFERENCE) -> None:
        self.min_observations = int(min_observations)
        self.min_difference = float(min_difference)
        self.history: list[dict[str, Any]] = []

    def observe(self, *, deltas: Mapping[str, float], need_closed: bool) -> dict[str, Any]:
        """Одно наблюдение: сдвиги состояния по ключам и исход — закрылась ли потребность."""
        rec = {"deltas": {k: float(deltas.get(k, 0.0)) for k in FAST_STATE_KEYS},
               "need_closed": bool(need_closed)}
        self.history.append(rec)
        return rec

    def derive(self) -> dict[str, Any]:
        """Вывод отображения по собственной истории исходов."""
        per_key: dict[str, Any] = {}
        good_up: list[str] = []
        good_down: list[str] = []
        for key in FAST_STATE_KEYS:
            ups = [h["need_closed"] for h in self.history if h["deltas"].get(key, 0.0) > 0]
            downs = [h["need_closed"] for h in self.history if h["deltas"].get(key, 0.0) < 0]
            n_up, n_down = len(ups), len(downs)
            rate_up = (sum(ups) / n_up) if n_up else None
            rate_down = (sum(downs) / n_down) if n_down else None
            enough = (n_up + n_down) >= self.min_observations and n_up > 0 and n_down > 0
            verdict = "недостаточно наблюдений"
            chosen = None
            if enough:
                diff = (rate_up or 0.0) - (rate_down or 0.0)
                if abs(diff) >= self.min_difference:
                    if diff > 0:
                        verdict = "рост — облегчение"
                        chosen = "up"
                        good_up.append(key)
                    else:
                        verdict = "снижение — облегчение"
                        chosen = "down"
                        good_down.append(key)
                else:
                    verdict = "разницы нет — ключ не участвует"
            per_key[key] = {
                "observations_up": n_up, "observations_down": n_down,
                "closure_rate_when_up": rate_up, "closure_rate_when_down": rate_down,
                "verdict": verdict, "chosen_direction": chosen,
            }
        return {
            "mapping_source": "core_own_outcome_history",
            "observations_total": len(self.history),
            "min_observations": self.min_observations,
            "min_difference": self.min_difference,
            "good_up": good_up, "good_down": good_down,
            "per_key": per_key,
            "derived": bool(good_up or good_down),
        }

    def value_with_learned_mapping(self, before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
        """Ценность дела по отображению, выведенному ядром."""
        m = self.derive()
        def g(state: Mapping[str, Any], key: str) -> float:
            return float(state.get(key, 0.5))
        relief = 0.0
        parts = {}
        for k in m["good_up"]:
            parts[f"{k}_up"] = round(g(after, k) ** 2 - g(before, k) ** 2, 8)
            relief += parts[f"{k}_up"]
        for k in m["good_down"]:
            parts[f"{k}_down"] = round(g(before, k) ** 2 - g(after, k) ** 2, 8)
            relief += parts[f"{k}_down"]
        return {"mapping_source": m["mapping_source"], "relief_parts": parts,
                "relief": round(relief, 8), "value": round(relief, 8),
                "derived": m["derived"]}
